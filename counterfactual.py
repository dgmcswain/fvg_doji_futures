"""Counterfactual shadow-trade simulator for post-session filter-alpha analysis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from config import ContractConfig, LoggingConfig, extract_root_symbol
from infrastructure import compute_trading_date_et
from protocols import (
    Bar,
    ClockProtocol,
    CounterfactualRecord,
    CounterfactualStoreProtocol,
    EventLoggerProtocol,
    ExitReason,
    RejectedCandidate,
    Side,
    to_ticks,
)


@dataclass
class _VirtualTrade:
    """In-flight shadow bracket order tracked on raw LTF bars."""

    candidate: RejectedCandidate
    filled: bool = False
    entry_timestamp: datetime | None = None
    entry_price: Decimal | None = None
    bars_held: int = 0
    mfe_ticks: int = 0
    mae_ticks: int = 0


class NullCounterfactualTracker:
    """No-op CounterfactualTrackerProtocol implementation when disabled."""

    def record_rejection(self, candidate: RejectedCandidate) -> None:
        """Ignore rejected candidates."""

    def on_bar(self, bar: Bar, should_flatten: bool = False) -> list[CounterfactualRecord]:
        """Return no resolved records."""
        return []

    def flush(self, run_id: str | None = None) -> Path | None:
        """No-op flush."""
        return None

    def resolved_records(self) -> list[CounterfactualRecord]:
        """Return empty list."""
        return []

    def reset(self) -> None:
        """No-op reset."""


class CounterfactualTracker:
    """Simulates virtual OCO brackets for rejected raw FVG + Doji setups.

    Uses identical fill semantics as the backtester: next-bar open plus slippage,
    per-side commissions, worst-case SL-first intra-bar tie-breaker, and 16:45 ET
    auto-flatten. Persists resolved datasets via injected CounterfactualStoreProtocol.
    """

    def __init__(
        self,
        store: CounterfactualStoreProtocol,
        contract_config: ContractConfig,
        clock: ClockProtocol,
        logging_config: LoggingConfig | None = None,
        logger: EventLoggerProtocol | None = None,
        fill_on_close: bool = False,
    ) -> None:
        self._store = store
        self._contract = contract_config
        self._clock = clock
        self._logging_cfg = logging_config or LoggingConfig()
        self._logger = logger
        self._fill_on_close = fill_on_close

        self._tick_size = contract_config.tick_size
        self._slippage = Decimal(contract_config.slippage_ticks) * self._tick_size
        self._seen_keys: set[tuple[str, str, datetime]] = set()
        self._active: list[_VirtualTrade] = []
        self._resolved: list[CounterfactualRecord] = []
        self._unflushed: list[CounterfactualRecord] = []

    def _sym_key(self, symbol: str) -> str:
        if not symbol:
            return self._contract.active_root
        return extract_root_symbol(symbol, self._contract.symbol.keys())

    def _tick_size_for(self, symbol: str) -> Decimal:
        try:
            return self._contract.tick_size_for(symbol) if symbol else self._tick_size
        except KeyError:
            return self._tick_size

    def _slippage_for(self, symbol: str) -> Decimal:
        return Decimal(self._contract.slippage_ticks) * self._tick_size_for(symbol)

    def _point_value_for(self, symbol: str) -> float:
        try:
            return self._contract.point_value_for(symbol) if symbol else self._contract.point_value
        except KeyError:
            return self._contract.point_value

    def record_rejection(self, candidate: RejectedCandidate) -> None:
        """Register a rejected candidate deduplicated per (symbol_root, fvg_id, signal_timestamp)."""
        key = (
            self._sym_key(candidate.signal.symbol),
            candidate.signal.fvg_id,
            candidate.signal.timestamp,
        )
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)

        vt = _VirtualTrade(candidate=candidate)
        if self._fill_on_close:
            sig = candidate.signal
            slip = self._slippage_for(sig.symbol)
            entry_px = (
                sig.signal_price + slip
                if sig.side == Side.BUY
                else sig.signal_price - slip
            )
            vt.filled = True
            vt.entry_timestamp = sig.timestamp
            vt.entry_price = entry_px
        self._active.append(vt)

    def _finalize(
        self,
        vt: _VirtualTrade,
        exit_ts: datetime,
        exit_price: Decimal,
        exit_reason: ExitReason,
    ) -> CounterfactualRecord:
        assert vt.entry_timestamp is not None and vt.entry_price is not None
        sig = vt.candidate.signal
        if sig.side == Side.BUY:
            pnl_pts = exit_price - vt.entry_price
        else:
            pnl_pts = vt.entry_price - exit_price

        tick = self._tick_size_for(sig.symbol)
        pnl_ticks = to_ticks(pnl_pts, tick)
        gross_usd = float(pnl_pts) * self._point_value_for(sig.symbol)
        net_usd = gross_usd - (2.0 * self._contract.commission_per_side_usd)
        fvg_size_ticks = to_ticks(sig.fvg_top - sig.fvg_bottom, tick)

        record = CounterfactualRecord(
            signal_id=sig.signal_id,
            fvg_id=sig.fvg_id,
            symbol=sig.symbol,
            side=sig.side,
            rejection_reason=vt.candidate.reason,
            rejection_details=vt.candidate.details,
            signal_timestamp=sig.timestamp,
            entry_timestamp=vt.entry_timestamp,
            exit_timestamp=exit_ts,
            signal_price=sig.signal_price,
            hypothetical_entry_price=vt.entry_price,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            exit_price=exit_price,
            exit_reason=exit_reason,
            regime_state=sig.regime_snapshot.state,
            ha_body_ratio=sig.regime_snapshot.ha_body_ratio,
            ha_upper_wick_ratio=sig.regime_snapshot.ha_upper_wick_ratio,
            ha_lower_wick_ratio=sig.regime_snapshot.ha_lower_wick_ratio,
            fvg_size_ticks=fvg_size_ticks,
            fvg_age_bars=sig.fvg_age_bars,
            doji_body_ratio=sig.doji_body_ratio,
            stop_distance_ticks=sig.stop_distance_ticks,
            hypothetical_pnl_ticks=pnl_ticks,
            hypothetical_net_pnl_usd=round(net_usd, 4),
            mfe_ticks=vt.mfe_ticks,
            mae_ticks=vt.mae_ticks,
            bars_held=vt.bars_held,
        )
        self._resolved.append(record)
        self._unflushed.append(record)
        if self._logger is not None:
            self._logger.log(
                "counterfactual_resolved",
                {
                    "symbol": record.symbol,
                    "signal_id": record.signal_id,
                    "fvg_id": record.fvg_id,
                    "rejection_reason": record.rejection_reason.value,
                    "exit_reason": record.exit_reason.value,
                    "hypothetical_pnl_ticks": record.hypothetical_pnl_ticks,
                    "hypothetical_net_pnl_usd": record.hypothetical_net_pnl_usd,
                    "mfe_ticks": record.mfe_ticks,
                    "mae_ticks": record.mae_ticks,
                    "bars_held": record.bars_held,
                },
                timestamp=exit_ts,
            )
        return record

    def on_bar(self, bar: Bar, should_flatten: bool = False) -> list[CounterfactualRecord]:
        """Advance open shadow brackets matching bar.symbol against one closed raw LTF bar."""
        bar_key = self._sym_key(bar.symbol)
        newly_resolved: list[CounterfactualRecord] = []
        still_active: list[_VirtualTrade] = []

        for vt in self._active:
            sig = vt.candidate.signal
            if self._sym_key(sig.symbol) != bar_key:
                still_active.append(vt)
                continue
            tick = self._tick_size_for(sig.symbol)
            slip = self._slippage_for(sig.symbol)
            if not vt.filled:
                # Fill on next bar open + adverse slippage
                if bar.timestamp <= sig.timestamp:
                    still_active.append(vt)
                    continue
                vt.filled = True
                vt.entry_timestamp = bar.timestamp
                vt.entry_price = (
                    bar.open + slip
                    if sig.side == Side.BUY
                    else bar.open - slip
                )

            assert vt.entry_price is not None
            vt.bars_held += 1

            # Update MFE and MAE in ticks
            if sig.side == Side.BUY:
                fav = to_ticks(bar.high - vt.entry_price, tick)
                adv = to_ticks(vt.entry_price - bar.low, tick)
                hit_sl = bar.low <= sig.stop_loss
                hit_tp = bar.high >= sig.take_profit
            else:
                fav = to_ticks(vt.entry_price - bar.low, tick)
                adv = to_ticks(bar.high - vt.entry_price, tick)
                hit_sl = bar.high >= sig.stop_loss
                hit_tp = bar.low <= sig.take_profit

            vt.mfe_ticks = max(vt.mfe_ticks, fav)
            vt.mae_ticks = max(vt.mae_ticks, adv)

            # Worst-case SL-first tie-breaker
            if hit_sl:
                exit_px = (
                    sig.stop_loss - slip
                    if sig.side == Side.BUY
                    else sig.stop_loss + slip
                )
                newly_resolved.append(
                    self._finalize(vt, bar.timestamp, exit_px, ExitReason.STOP_LOSS)
                )
            elif hit_tp:
                newly_resolved.append(
                    self._finalize(vt, bar.timestamp, sig.take_profit, ExitReason.TAKE_PROFIT)
                )
            elif should_flatten:
                exit_px = (
                    bar.close - slip
                    if sig.side == Side.BUY
                    else bar.close + slip
                )
                newly_resolved.append(
                    self._finalize(vt, bar.timestamp, exit_px, ExitReason.AUTO_FLATTEN)
                )
            else:
                still_active.append(vt)

        self._active = still_active
        return newly_resolved

    def force_close_all(self, last_bar: Bar, reason: ExitReason = ExitReason.END_OF_DATA) -> list[CounterfactualRecord]:
        """Resolve any still-open shadow brackets at end of a backtest dataset."""
        closed: list[CounterfactualRecord] = []
        for vt in self._active:
            if not vt.filled:
                continue
            sig = vt.candidate.signal
            slip = self._slippage_for(sig.symbol)
            exit_px = (
                last_bar.close - slip
                if sig.side == Side.BUY
                else last_bar.close + slip
            )
            closed.append(self._finalize(vt, last_bar.timestamp, exit_px, reason))
        self._active.clear()
        return closed

    def flush(self, run_id: str | None = None) -> Path | None:
        """Persist unflushed resolved counterfactual records via CounterfactualStoreProtocol."""
        if not self._unflushed:
            return None
        batch = list(self._unflushed)
        self._unflushed.clear()

        if run_id:
            return self._store.save(batch, run_id=run_id)

        # Group by ET rollover date for live/paper persistence
        by_date: dict[date, list[CounterfactualRecord]] = defaultdict(list)
        for rec in batch:
            tdate = compute_trading_date_et(
                rec.signal_timestamp,
                tz_name=self._logging_cfg.timezone,
                rollover_time_et=self._logging_cfg.rollover_time_et,
            )
            by_date[tdate].append(rec)

        last_path: Path | None = None
        for tdate, recs in sorted(by_date.items()):
            last_path = self._store.save(recs, trading_date=tdate)
        return last_path

    def resolved_records(self) -> list[CounterfactualRecord]:
        """Return all resolved counterfactual records accumulated in memory."""
        return list(self._resolved)

    def reset(self) -> None:
        """Reset active, resolved, and deduplication state."""
        self._seen_keys.clear()
        self._active.clear()
        self._resolved.clear()
        self._unflushed.clear()
