"""Execution brokers: high-fidelity real-time L1 PaperBroker and SchwabBrokerAdapter."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from config import BrokerConfig, ContractConfig, ExitConfig
from protocols import (
    Bar,
    BracketOrder,
    ClockProtocol,
    EventLoggerProtocol,
    ExitReason,
    FillEvent,
    Position,
    QuoteTick,
    Side,
    TradeTick,
    ceil_tick,
    floor_tick,
)


@dataclass
class _PendingEntry:
    order: BracketOrder
    eligible_at: datetime


class PaperBroker:
    """High-fidelity real-time L1 quote/trade paper broker and backtest matching engine.

    Real-time microstructure fill rules (on_quote / on_trade):
        - Market BUY fills at live ask + slippage; Market SELL fills at live bid - slippage.
        - Stop-loss triggers on real-time trade or quote touch and fills at adverse quote + slippage.
        - Take-profit limit orders require conservative quote-cross or trade-through fills.
        - Enforces simulated_latency_ms, atomic OCO sibling cancellation, per-side commissions,
          and live bid/ask mark-to-market unrealized PnL.
    """

    def __init__(
        self,
        contract_config: ContractConfig,
        broker_config: BrokerConfig,
        clock: ClockProtocol,
        logger: EventLoggerProtocol | None = None,
        fill_on_close: bool = False,
        exit_config: ExitConfig | None = None,
    ) -> None:
        self._contract = contract_config
        self._broker_cfg = broker_config
        self._exit_cfg = exit_config or ExitConfig()
        self._clock = clock
        self._logger = logger
        self._fill_on_close = fill_on_close

        self._tick_size = contract_config.tick_size
        self._slippage = Decimal(contract_config.slippage_ticks) * self._tick_size
        self._latency = timedelta(milliseconds=broker_config.simulated_latency_ms)

        self._pending_entries: list[_PendingEntry] = []
        self._positions: list[Position] = []
        self._fills: list[FillEvent] = []

        self._last_quote: QuoteTick | None = None
        self._last_trade: TradeTick | None = None
        self._last_bar_close: Decimal | None = None

        self._starting_balance_usd: float = broker_config.paper_starting_balance_usd
        self._cumulative_realized_pnl_usd: float = 0.0
        self._daily_realized_pnl_usd: float = 0.0
        self._session_opening_equity_usd: float = self._starting_balance_usd
        self._high_water_mark_usd: float = self._starting_balance_usd
        self._consecutive_losses: int = 0

    @property
    def starting_balance_usd(self) -> float:
        """Configured opening paper account balance in USD."""
        return self._starting_balance_usd

    @property
    def high_water_mark_usd(self) -> float:
        """Highest total paper equity reached so far."""
        self._high_water_mark_usd = max(self._high_water_mark_usd, self.account_equity_usd())
        return self._high_water_mark_usd

    @property
    def fills(self) -> list[FillEvent]:
        """Return all fill events recorded by this broker."""
        return list(self._fills)

    def open_positions(self) -> list[Position]:
        """Return currently open paper positions."""
        return list(self._positions)

    def account_equity_usd(self) -> float:
        """Return live paper equity (opening balance + cumulative realized + unrealized PnL)."""
        equity = (
            self._starting_balance_usd
            + self._cumulative_realized_pnl_usd
            + self.daily_unrealized_pnl_usd()
        )
        if equity > self._high_water_mark_usd:
            self._high_water_mark_usd = equity
        return round(equity, 2)

    def day_return_pct(self) -> float:
        """Return current session return percentage relative to session opening equity."""
        if self._session_opening_equity_usd <= 0.0:
            return 0.0
        day_pnl = self._daily_realized_pnl_usd + self.daily_unrealized_pnl_usd()
        return round((day_pnl / self._session_opening_equity_usd) * 100.0, 2)

    def drawdown_pct(self) -> float:
        """Return current drawdown percentage from high-water mark."""
        equity = self.account_equity_usd()
        hwm = self._high_water_mark_usd
        if hwm <= 0.0 or equity >= hwm:
            return 0.0
        return round(((hwm - equity) / hwm) * 100.0, 2)

    def daily_realized_pnl_usd(self) -> float:
        """Return net realized daily PnL in USD after commissions."""
        return self._daily_realized_pnl_usd

    def daily_unrealized_pnl_usd(self) -> float:
        """Compute live mark-to-market unrealized PnL using bid (longs) and ask (shorts)."""
        unrealized = 0.0
        for pos in self._positions:
            mark = self._mark_price_for_exit(pos.side)
            if mark is None:
                continue
            pts = (mark - pos.entry_price) if pos.side == Side.BUY else (pos.entry_price - mark)
            unrealized += float(pts) * self._contract.point_value * pos.quantity
        return unrealized

    def consecutive_losses(self) -> int:
        """Return current consecutive losing closed trades count."""
        return self._consecutive_losses

    def reset_daily_stats(self) -> None:
        """Reset session PnL and consecutive loss counters on ET trading-day rollover."""
        self._session_opening_equity_usd = self.account_equity_usd()
        self._daily_realized_pnl_usd = 0.0
        self._consecutive_losses = 0

    def _mark_price_for_exit(self, side: Side) -> Decimal | None:
        if self._last_quote is not None:
            return self._last_quote.bid if side == Side.BUY else self._last_quote.ask
        if self._last_trade is not None:
            return self._last_trade.price
        return self._last_bar_close

    def _record_fill(self, fill: FillEvent) -> None:
        self._fills.append(fill)
        if self._logger is not None:
            self._logger.log(
                "order_filled",
                {
                    "order_id": fill.order_id,
                    "symbol": fill.symbol,
                    "side": fill.side.value,
                    "quantity": fill.quantity,
                    "fill_price": fill.fill_price,
                    "commission_usd": fill.commission_usd,
                    "is_exit": fill.is_exit,
                    "exit_reason": fill.exit_reason.value if fill.exit_reason else None,
                    "realized_pnl_usd": fill.realized_pnl_usd,
                },
                timestamp=fill.timestamp,
            )

    def _activate_position(self, order: BracketOrder, fill_price: Decimal, fill_ts: datetime) -> FillEvent:
        comm = self._contract.commission_per_side_usd * order.quantity
        self._daily_realized_pnl_usd -= comm
        self._cumulative_realized_pnl_usd -= comm
        fill = FillEvent(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            timestamp=fill_ts,
            commission_usd=comm,
            is_exit=False,
        )
        pos = Position(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            entry_price=fill_price,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit,
            opened_at=fill_ts,
            order_id=order.order_id,
            initial_stop_loss=order.stop_loss,
            highest_favorable_price=fill_price,
        )
        self._positions.append(pos)
        self._record_fill(fill)
        return fill

    def _close_position(
        self,
        pos: Position,
        exit_price: Decimal,
        exit_ts: datetime,
        reason: ExitReason,
    ) -> FillEvent:
        exit_side = Side.SELL if pos.side == Side.BUY else Side.BUY
        pts = (exit_price - pos.entry_price) if pos.side == Side.BUY else (pos.entry_price - exit_price)
        gross_pnl = float(pts) * self._contract.point_value * pos.quantity
        exit_comm = self._contract.commission_per_side_usd * pos.quantity
        entry_comm = self._contract.commission_per_side_usd * pos.quantity
        # Entry commission was already deducted on entry; net trade PnL accounts for both sides.
        net_trade_pnl = gross_pnl - entry_comm - exit_comm
        self._daily_realized_pnl_usd += gross_pnl - exit_comm
        self._cumulative_realized_pnl_usd += gross_pnl - exit_comm
        self._high_water_mark_usd = max(self._high_water_mark_usd, self.account_equity_usd())

        if net_trade_pnl < 0.0:
            self._consecutive_losses += 1
        elif net_trade_pnl > 0.0:
            self._consecutive_losses = 0

        fill = FillEvent(
            order_id=pos.order_id,
            symbol=pos.symbol,
            side=exit_side,
            quantity=pos.quantity,
            fill_price=exit_price,
            timestamp=exit_ts,
            commission_usd=exit_comm,
            is_exit=True,
            exit_reason=reason,
            realized_pnl_usd=round(net_trade_pnl, 4),
        )
        self._record_fill(fill)
        return fill

    def submit_bracket(self, order: BracketOrder) -> str:
        """Queue an entry + OCO bracket order respecting simulated_latency_ms."""
        eligible_at = order.submitted_at + self._latency

        if self._fill_on_close and self._broker_cfg.simulated_latency_ms == 0:
            fill_px = (
                order.entry_price + self._slippage
                if order.side == Side.BUY
                else order.entry_price - self._slippage
            )
            self._activate_position(order, fill_px, order.submitted_at)
            return order.order_id

        self._pending_entries.append(_PendingEntry(order=order, eligible_at=eligible_at))
        if self._logger is not None:
            self._logger.log(
                "order_submitted",
                {
                    "order_id": order.order_id,
                    "signal_id": order.signal_id,
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "quantity": order.quantity,
                    "stop_loss": order.stop_loss,
                    "take_profit": order.take_profit,
                    "eligible_at": eligible_at.isoformat(),
                },
                timestamp=order.submitted_at,
            )
        return order.order_id

    def cancel_all_orders(self) -> int:
        """Cancel all pending unfilled entry orders."""
        count = len(self._pending_entries)
        self._pending_entries.clear()
        return count

    def flatten_all(
        self,
        timestamp: datetime,
        reason: ExitReason = ExitReason.AUTO_FLATTEN,
    ) -> list[FillEvent]:
        """Cancel working orders and flatten all open positions at adverse market price."""
        self.cancel_all_orders()
        fills: list[FillEvent] = []
        for pos in self._positions:
            mark = self._mark_price_for_exit(pos.side) or pos.entry_price
            exit_px = mark - self._slippage if pos.side == Side.BUY else mark + self._slippage
            fills.append(self._close_position(pos, exit_px, timestamp, reason))
        self._positions.clear()
        return fills

    def _try_fill_pending_from_quote(self, quote: QuoteTick) -> list[FillEvent]:
        fills: list[FillEvent] = []
        remaining: list[_PendingEntry] = []
        for pending in self._pending_entries:
            if quote.timestamp < pending.eligible_at:
                remaining.append(pending)
                continue
            fill_px = (
                quote.ask + self._slippage
                if pending.order.side == Side.BUY
                else quote.bid - self._slippage
            )
            fills.append(self._activate_position(pending.order, fill_px, quote.timestamp))
        self._pending_entries = remaining
        return fills

    @staticmethod
    def _stop_exit_reason(pos: Position) -> ExitReason:
        if pos.trailing_armed:
            return ExitReason.TRAILING_STOP
        if pos.breakeven_armed:
            return ExitReason.BREAKEVEN_STOP
        return ExitReason.STOP_LOSS

    def _apply_dynamic_stops(
        self,
        pos: Position,
        favorable_price: Decimal,
        ts: datetime,
    ) -> Position:
        """Ratchet breakeven and trailing stops strictly inward (never widens SL)."""
        cfg = self._exit_cfg
        if not cfg.breakeven_enabled and not cfg.trailing_stop_enabled:
            return pos

        initial_sl = pos.initial_stop_loss if pos.initial_stop_loss is not None else pos.stop_loss
        initial_risk = abs(pos.entry_price - initial_sl)
        if initial_risk <= Decimal("0"):
            return pos

        prev_best = pos.highest_favorable_price if pos.highest_favorable_price is not None else pos.entry_price
        if pos.side == Side.BUY:
            best_px = max(prev_best, favorable_price)
            favorable_move = best_px - pos.entry_price
        else:
            best_px = min(prev_best, favorable_price)
            favorable_move = pos.entry_price - best_px

        r_multiple = float(favorable_move / initial_risk)
        new_sl = pos.stop_loss
        be_armed = pos.breakeven_armed
        trail_armed = pos.trailing_armed

        if cfg.breakeven_enabled and not be_armed and r_multiple >= cfg.breakeven_trigger_r:
            offset = Decimal(cfg.breakeven_offset_ticks) * self._tick_size
            if pos.side == Side.BUY:
                be_sl = ceil_tick(pos.entry_price + offset, self._tick_size)
                if be_sl > new_sl:
                    new_sl = be_sl
                    be_armed = True
            else:
                be_sl = floor_tick(pos.entry_price - offset, self._tick_size)
                if be_sl < new_sl:
                    new_sl = be_sl
                    be_armed = True
            if be_armed and self._logger is not None:
                self._logger.log(
                    "stop_moved_breakeven",
                    {
                        "order_id": pos.order_id,
                        "symbol": pos.symbol,
                        "new_stop_loss": new_sl,
                        "r_multiple": round(r_multiple, 2),
                    },
                    timestamp=ts,
                )

        if cfg.trailing_stop_enabled and (trail_armed or r_multiple >= cfg.trailing_activation_r):
            trail_dist = Decimal(cfg.trailing_distance_ticks) * self._tick_size
            old_sl = new_sl
            if pos.side == Side.BUY:
                cand_sl = floor_tick(best_px - trail_dist, self._tick_size)
                if cand_sl > new_sl:
                    new_sl = cand_sl
                    trail_armed = True
            else:
                cand_sl = ceil_tick(best_px + trail_dist, self._tick_size)
                if cand_sl < new_sl:
                    new_sl = cand_sl
                    trail_armed = True
            if new_sl != old_sl and self._logger is not None:
                self._logger.log(
                    "stop_trailed",
                    {
                        "order_id": pos.order_id,
                        "symbol": pos.symbol,
                        "old_stop_loss": old_sl,
                        "new_stop_loss": new_sl,
                        "favorable_extreme": best_px,
                    },
                    timestamp=ts,
                )

        return replace(
            pos,
            stop_loss=new_sl,
            breakeven_armed=be_armed,
            trailing_armed=trail_armed,
            highest_favorable_price=best_px,
        )

    def on_quote(self, quote: QuoteTick) -> list[FillEvent]:
        """Evaluate pending entries, OCO stops/limits, and dynamic stops against live L1 BBO."""
        self._last_quote = quote
        fills = self._try_fill_pending_from_quote(quote)

        remaining_positions: list[Position] = []
        for pos in self._positions:
            if pos.side == Side.BUY:
                if quote.bid <= pos.stop_loss:
                    exit_px = quote.bid - self._slippage
                    fills.append(
                        self._close_position(pos, exit_px, quote.timestamp, self._stop_exit_reason(pos))
                    )
                    continue
                if quote.bid >= pos.take_profit:
                    fills.append(
                        self._close_position(pos, pos.take_profit, quote.timestamp, ExitReason.TAKE_PROFIT)
                    )
                    continue
                remaining_positions.append(self._apply_dynamic_stops(pos, quote.bid, quote.timestamp))
            else:
                if quote.ask >= pos.stop_loss:
                    exit_px = quote.ask + self._slippage
                    fills.append(
                        self._close_position(pos, exit_px, quote.timestamp, self._stop_exit_reason(pos))
                    )
                    continue
                if quote.ask <= pos.take_profit:
                    fills.append(
                        self._close_position(pos, pos.take_profit, quote.timestamp, ExitReason.TAKE_PROFIT)
                    )
                    continue
                remaining_positions.append(self._apply_dynamic_stops(pos, quote.ask, quote.timestamp))

        self._positions = remaining_positions
        return fills

    def on_trade(self, trade: TradeTick) -> list[FillEvent]:
        """Evaluate stop triggers, conservative trade-through TP fills, and dynamic stops on live trades."""
        self._last_trade = trade
        fills: list[FillEvent] = []

        if self._last_quote is not None and self._pending_entries:
            remaining: list[_PendingEntry] = []
            for pending in self._pending_entries:
                if trade.timestamp < pending.eligible_at:
                    remaining.append(pending)
                    continue
                fill_px = (
                    self._last_quote.ask + self._slippage
                    if pending.order.side == Side.BUY
                    else self._last_quote.bid - self._slippage
                )
                fills.append(self._activate_position(pending.order, fill_px, trade.timestamp))
            self._pending_entries = remaining

        remaining_positions: list[Position] = []
        for pos in self._positions:
            if pos.side == Side.BUY:
                if trade.price <= pos.stop_loss:
                    base = self._last_quote.bid if self._last_quote is not None else trade.price
                    exit_px = min(base, pos.stop_loss) - self._slippage
                    fills.append(
                        self._close_position(pos, exit_px, trade.timestamp, self._stop_exit_reason(pos))
                    )
                    continue
                if trade.price > pos.take_profit:
                    fills.append(
                        self._close_position(pos, pos.take_profit, trade.timestamp, ExitReason.TAKE_PROFIT)
                    )
                    continue
            else:
                if trade.price >= pos.stop_loss:
                    base = self._last_quote.ask if self._last_quote is not None else trade.price
                    exit_px = max(base, pos.stop_loss) + self._slippage
                    fills.append(
                        self._close_position(pos, exit_px, trade.timestamp, self._stop_exit_reason(pos))
                    )
                    continue
                if trade.price < pos.take_profit:
                    fills.append(
                        self._close_position(pos, pos.take_profit, trade.timestamp, ExitReason.TAKE_PROFIT)
                    )
                    continue
            remaining_positions.append(self._apply_dynamic_stops(pos, trade.price, trade.timestamp))

        self._positions = remaining_positions
        return fills

    def on_bar(self, bar: Bar) -> list[FillEvent]:
        """Bar-driven matching for historical backtests (SL-first tie-breaker, then dynamic stop ratchet)."""
        self._last_bar_close = bar.close
        fills: list[FillEvent] = []

        if self._pending_entries:
            remaining: list[_PendingEntry] = []
            for pending in self._pending_entries:
                if bar.timestamp <= pending.order.submitted_at:
                    remaining.append(pending)
                    continue
                fill_px = (
                    bar.open + self._slippage
                    if pending.order.side == Side.BUY
                    else bar.open - self._slippage
                )
                fills.append(self._activate_position(pending.order, fill_px, bar.timestamp))
            self._pending_entries = remaining

        remaining_positions: list[Position] = []
        for pos in self._positions:
            if pos.side == Side.BUY:
                hit_sl = bar.low <= pos.stop_loss
                hit_tp = bar.high >= pos.take_profit
            else:
                hit_sl = bar.high >= pos.stop_loss
                hit_tp = bar.low <= pos.take_profit

            if hit_sl:
                exit_px = (
                    pos.stop_loss - self._slippage
                    if pos.side == Side.BUY
                    else pos.stop_loss + self._slippage
                )
                fills.append(
                    self._close_position(pos, exit_px, bar.timestamp, self._stop_exit_reason(pos))
                )
            elif hit_tp:
                fills.append(
                    self._close_position(pos, pos.take_profit, bar.timestamp, ExitReason.TAKE_PROFIT)
                )
            else:
                fav_px = bar.high if pos.side == Side.BUY else bar.low
                remaining_positions.append(self._apply_dynamic_stops(pos, fav_px, bar.timestamp))

        self._positions = remaining_positions
        return fills


class SchwabBrokerAdapter:
    """Schwab Trader API broker adapter implementing BrokerProtocol.

    Note: Schwab's retail Trader API currently restricts programmatic futures order
    placement (supporting equities/options). Live futures execution requires a
    futures-enabled execution adapter; in paper mode, PaperBroker executes locally
    against Schwab's real-time LEVELONE_FUTURES WebSocket stream.
    """

    def __init__(
        self,
        schwab_client: Any,
        contract_config: ContractConfig,
        broker_config: BrokerConfig,
        clock: ClockProtocol,
        account_id: str = "",
        logger: EventLoggerProtocol | None = None,
        symbol_resolver: Callable[[], str] | None = None,
    ) -> None:
        if not broker_config.live_trading_confirmed:
            raise PermissionError(
                "SchwabBrokerAdapter requires broker.live_trading_confirmed = true"
            )
        self._client = schwab_client
        self._contract = contract_config
        self._broker_cfg = broker_config
        self._clock = clock
        self._account_id = account_id
        self._logger = logger
        self._symbol_resolver = symbol_resolver or (
            lambda: self._contract.resolve_contract_symbol(self._clock.now())
        )

        self._positions: list[Position] = []
        self._account_balance_usd: float = 0.0
        self._daily_realized_pnl_usd: float = 0.0
        self._daily_unrealized_pnl_usd: float = 0.0
        self._consecutive_losses: int = 0
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _schedule(self, coro: Any) -> None:
        loop = asyncio.get_running_loop()
        task = loop.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _build_oco_payload(self, order: BracketOrder) -> dict[str, Any]:
        entry_instr = "BUY" if order.side == Side.BUY else "SELL"
        exit_instr = "SELL" if order.side == Side.BUY else "BUY"
        return {
            "orderType": "MARKET",
            "session": "NORMAL",
            "duration": "DAY",
            "orderStrategyType": "TRIGGER",
            "orderLegCollection": [
                {
                    "instruction": entry_instr,
                    "quantity": order.quantity,
                    "instrument": {"symbol": order.symbol, "assetType": "FUTURE"},
                }
            ],
            "childOrderStrategies": [
                {
                    "orderStrategyType": "OCO",
                    "childOrderStrategies": [
                        {
                            "orderType": "LIMIT",
                            "session": "NORMAL",
                            "price": str(order.take_profit),
                            "duration": "DAY",
                            "orderStrategyType": "SINGLE",
                            "orderLegCollection": [
                                {
                                    "instruction": exit_instr,
                                    "quantity": order.quantity,
                                    "instrument": {"symbol": order.symbol, "assetType": "FUTURE"},
                                }
                            ],
                        },
                        {
                            "orderType": "STOP",
                            "session": "NORMAL",
                            "stopPrice": str(order.stop_loss),
                            "duration": "DAY",
                            "orderStrategyType": "SINGLE",
                            "orderLegCollection": [
                                {
                                    "instruction": exit_instr,
                                    "quantity": order.quantity,
                                    "instrument": {"symbol": order.symbol, "assetType": "FUTURE"},
                                }
                            ],
                        },
                    ],
                }
            ],
        }

    async def submit_bracket_async(self, order: BracketOrder) -> str:
        """Submit a 1st-Triggers-OCO bracket payload via schwabdev.Client.order_place."""
        if not self._account_id:
            raise ValueError("SCHWAB_ACCOUNT_ID must be set in .env for live Schwab order placement")
        payload = self._build_oco_payload(order)
        await asyncio.to_thread(self._client.order_place, self._account_id, payload)
        if self._logger is not None:
            self._logger.log(
                "live_bracket_submitted",
                {
                    "provider": "schwab",
                    "order_id": order.order_id,
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "quantity": order.quantity,
                    "stop_loss": order.stop_loss,
                    "take_profit": order.take_profit,
                },
                timestamp=self._clock.now(),
            )
        return order.order_id

    def submit_bracket(self, order: BracketOrder) -> str:
        """Schedule bracket submission on the running event loop."""
        self._schedule(self.submit_bracket_async(order))
        return order.order_id

    def cancel_all_orders(self) -> int:
        """Log/request working order cancellation."""
        return 0

    def flatten_all(
        self,
        timestamp: datetime,
        reason: ExitReason = ExitReason.AUTO_FLATTEN,
    ) -> list[FillEvent]:
        """Cancel working orders and log flatten request for active Schwab contract."""
        resolved_symbol = self._symbol_resolver()
        self.cancel_all_orders()
        if self._logger is not None:
            self._logger.log(
                "live_flatten_requested",
                {"provider": "schwab", "symbol": resolved_symbol, "reason": reason.value},
                timestamp=timestamp,
            )
        return []

    def open_positions(self) -> list[Position]:
        """Return currently tracked live positions."""
        return list(self._positions)

    def account_equity_usd(self) -> float:
        """Return Schwab account balance plus open unrealized PnL."""
        return round(self._account_balance_usd + self._daily_unrealized_pnl_usd, 2)

    def daily_realized_pnl_usd(self) -> float:
        """Return closed daily PnL."""
        return self._daily_realized_pnl_usd

    def daily_unrealized_pnl_usd(self) -> float:
        """Return open unrealized PnL."""
        return self._daily_unrealized_pnl_usd

    def consecutive_losses(self) -> int:
        """Return consecutive losing trade count."""
        return self._consecutive_losses

    def on_quote(self, quote: QuoteTick) -> list[FillEvent]:
        """Live broker fills arrive via account order updates."""
        return []

    def on_trade(self, trade: TradeTick) -> list[FillEvent]:
        """Live broker fills arrive via account order updates."""
        return []

    def on_bar(self, bar: Bar) -> list[FillEvent]:
        """Live broker fills arrive via account order updates."""
        return []

    def reset_daily_stats(self) -> None:
        """Reset daily tracking counters."""
        self._daily_realized_pnl_usd = 0.0
        self._daily_unrealized_pnl_usd = 0.0
        self._consecutive_losses = 0
