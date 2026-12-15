"""Event-driven backtest runner sharing identical domain engines with live execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from config import AppSettings, RegimeMode
from infrastructure import SimulatedClock, compute_trading_date_et
from protocols import (
    Bar,
    BarAggregatorProtocol,
    BracketOrder,
    BrokerProtocol,
    CounterfactualTrackerProtocol,
    EventLoggerProtocol,
    ExitReason,
    FillEvent,
    RegimeFilterProtocol,
    RegimeState,
    RejectedCandidate,
    RiskManagerProtocol,
    Side,
    StrategyProtocol,
)


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """Completed round-trip backtest trade record."""

    order_id: str
    symbol: str
    side: str
    quantity: int
    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_price: float
    exit_price: float
    exit_reason: str
    net_pnl_usd: float


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Summary performance and counterfactual filter-alpha metrics."""

    regime_mode: str
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    profit_factor: float
    net_pnl_usd: float
    max_drawdown_usd: float
    expectancy_usd: float
    filtered_counterfactuals: int
    counterfactual_win_rate: float
    counterfactual_net_pnl_usd: float
    filter_value_added_usd: float
    trades_csv_path: Path | None = None
    counterfactuals_path: Path | None = None


class Backtester:
    """Event-driven backtester reusing exact production domain protocols via DI."""

    def __init__(
        self,
        settings: AppSettings,
        aggregator: BarAggregatorProtocol,
        regime_filter: RegimeFilterProtocol,
        strategy: StrategyProtocol,
        risk_manager: RiskManagerProtocol,
        broker: BrokerProtocol,
        counterfactual_tracker: CounterfactualTrackerProtocol,
        clock: SimulatedClock,
        logger: EventLoggerProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._aggregator = aggregator
        self._regime_filter = regime_filter
        self._strategy = strategy
        self._risk_manager = risk_manager
        self._broker = broker
        self._counterfactuals = counterfactual_tracker
        self._clock = clock
        self._logger = logger

        self._order_seq: int = 0
        self._entry_fills: dict[str, FillEvent] = {}
        self._closed_trades: list[ClosedTrade] = []

    def _record_fills(self, fills: list[FillEvent]) -> None:
        for fill in fills:
            if not fill.is_exit:
                self._entry_fills[fill.order_id] = fill
            else:
                entry = self._entry_fills.pop(fill.order_id, None)
                if entry is not None:
                    self._closed_trades.append(
                        ClosedTrade(
                            order_id=fill.order_id,
                            symbol=fill.symbol,
                            side=entry.side.value,
                            quantity=fill.quantity,
                            entry_timestamp=entry.timestamp,
                            exit_timestamp=fill.timestamp,
                            entry_price=float(entry.fill_price),
                            exit_price=float(fill.fill_price),
                            exit_reason=fill.exit_reason.value if fill.exit_reason else "",
                            net_pnl_usd=fill.realized_pnl_usd,
                        )
                    )

    def run(self, bars: list[Bar], run_id: str | None = None) -> BacktestMetrics:
        """Execute chronological bar-by-bar event loop with zero lookahead."""
        self._order_seq = 0
        self._entry_fills.clear()
        self._closed_trades.clear()

        current_trading_date: date | None = None
        last_bar: Bar | None = None

        for bar in bars:
            self._clock.set(bar.timestamp)
            last_bar = bar

            bar_date = compute_trading_date_et(
                bar.timestamp,
                tz_name=self._settings.logging.timezone,
                rollover_time_et=self._settings.logging.rollover_time_et,
            )
            if current_trading_date is not None and bar_date != current_trading_date:
                self._broker.reset_daily_stats()
            current_trading_date = bar_date

            should_flatten = self._risk_manager.should_flatten(bar.timestamp)

            # 1. Advance broker and counterfactual tracker on incoming raw bar
            self._record_fills(self._broker.on_bar(bar))
            self._counterfactuals.on_bar(bar, should_flatten=should_flatten)

            if should_flatten and self._broker.open_positions():
                self._record_fills(self._broker.flatten_all(bar.timestamp, ExitReason.AUTO_FLATTEN))

            if self._settings.exit.hard_daily_loss_flatten and self._broker.open_positions():
                total_pnl = self._broker.daily_realized_pnl_usd() + self._broker.daily_unrealized_pnl_usd()
                if total_pnl <= -self._settings.risk.max_daily_loss_usd:
                    self._record_fills(self._broker.flatten_all(bar.timestamp, ExitReason.DAILY_LOSS_KILL))

            # 2. Zero-lookahead HTF rollup: HTF bar emits ONLY on period close <= bar.timestamp
            closed_htf = self._aggregator.update(bar)
            if closed_htf is not None:
                self._regime_filter.on_htf_bar(closed_htf)
            regime_snapshot = self._regime_filter.on_ltf_bar(bar)

            if self._settings.exit.exit_on_regime_flip and regime_snapshot.warmed_up and self._broker.open_positions():
                should_flip_exit = any(
                    (
                        pos.side == Side.BUY
                        and (
                            regime_snapshot.state == RegimeState.BEARISH
                            or (
                                self._settings.exit.exit_on_regime_neutral
                                and regime_snapshot.state == RegimeState.NEUTRAL
                            )
                        )
                    )
                    or (
                        pos.side == Side.SELL
                        and (
                            regime_snapshot.state == RegimeState.BULLISH
                            or (
                                self._settings.exit.exit_on_regime_neutral
                                and regime_snapshot.state == RegimeState.NEUTRAL
                            )
                        )
                    )
                    for pos in self._broker.open_positions()
                )
                if should_flip_exit:
                    self._record_fills(self._broker.flatten_all(bar.timestamp, ExitReason.REGIME_FLIP))

            # 3. Evaluate raw-LTF FVG + Doji state machine
            evaluation = self._strategy.on_bar(bar, regime_snapshot)

            for rejected in evaluation.rejected:
                self._counterfactuals.record_rejection(rejected)

            if evaluation.signal is None:
                continue

            # 4. Pre-trade risk & session validation
            qty, reject_reason, details = self._risk_manager.evaluate_signal(
                signal=evaluation.signal,
                open_positions=len(self._broker.open_positions()),
                daily_realized_pnl_usd=self._broker.daily_realized_pnl_usd(),
                daily_unrealized_pnl_usd=self._broker.daily_unrealized_pnl_usd(),
                consecutive_losses=self._broker.consecutive_losses(),
                now=bar.timestamp,
            )
            if reject_reason is not None or qty <= 0:
                assert reject_reason is not None
                self._counterfactuals.record_rejection(
                    RejectedCandidate(
                        signal=evaluation.signal,
                        reason=reject_reason,
                        details=details,
                    )
                )
                continue

            # 5. Submit OCO bracket order
            self._order_seq += 1
            order = BracketOrder(
                order_id=f"BT-{self._order_seq:06d}",
                signal_id=evaluation.signal.signal_id,
                symbol=evaluation.signal.symbol,
                side=evaluation.signal.side,
                quantity=qty,
                entry_price=evaluation.signal.signal_price,
                stop_loss=evaluation.signal.stop_loss,
                take_profit=evaluation.signal.take_profit,
                submitted_at=bar.timestamp,
            )
            self._broker.submit_bracket(order)

        # Cleanly close any open positions/counterfactuals at dataset end
        if last_bar is not None:
            if self._broker.open_positions():
                self._record_fills(self._broker.flatten_all(last_bar.timestamp, ExitReason.END_OF_DATA))
            if hasattr(self._counterfactuals, "force_close_all"):
                self._counterfactuals.force_close_all(last_bar, ExitReason.END_OF_DATA)

        effective_run_id = run_id or f"{self._settings.regime.mode.value.lower()}"
        trades_csv_path = self._write_trades_csv(effective_run_id)
        cf_path = self._counterfactuals.flush(run_id=effective_run_id)

        return self._compute_metrics(trades_csv_path=trades_csv_path, cf_path=cf_path)

    def _write_trades_csv(self, run_id: str) -> Path | None:
        output_dir = self._settings.counterfactual.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"backtest_trades_{run_id}.csv"
        if self._closed_trades:
            rows = [asdict(t) for t in self._closed_trades]
            for row in rows:
                row["entry_timestamp"] = row["entry_timestamp"].isoformat()
                row["exit_timestamp"] = row["exit_timestamp"].isoformat()
            pd.DataFrame(rows).to_csv(path, index=False)
        else:
            pd.DataFrame(
                columns=[
                    "order_id",
                    "symbol",
                    "side",
                    "quantity",
                    "entry_timestamp",
                    "exit_timestamp",
                    "entry_price",
                    "exit_price",
                    "exit_reason",
                    "net_pnl_usd",
                ]
            ).to_csv(path, index=False)
        return path

    def _compute_metrics(
        self,
        trades_csv_path: Path | None,
        cf_path: Path | None,
    ) -> BacktestMetrics:
        pnls = [t.net_pnl_usd for t in self._closed_trades]
        total = len(pnls)
        wins = sum(1 for p in pnls if p > 0.0)
        losses = sum(1 for p in pnls if p < 0.0)
        win_rate = (wins / total) if total > 0 else 0.0

        gross_profit = sum(p for p in pnls if p > 0.0)
        gross_loss = abs(sum(p for p in pnls if p < 0.0))
        if gross_loss > 0.0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        net_pnl = sum(pnls)
        expectancy = (net_pnl / total) if total > 0 else 0.0

        equity = 0.0
        peak = 0.0
        max_dd = 0.0
        for p in pnls:
            equity += p
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)

        cf_records = self._counterfactuals.resolved_records()
        cf_count = len(cf_records)
        cf_wins = sum(1 for r in cf_records if r.hypothetical_net_pnl_usd > 0.0)
        cf_win_rate = (cf_wins / cf_count) if cf_count > 0 else 0.0
        cf_net_pnl = sum(r.hypothetical_net_pnl_usd for r in cf_records)

        return BacktestMetrics(
            regime_mode=self._settings.regime.mode.value,
            total_trades=total,
            wins=wins,
            losses=losses,
            win_rate=round(win_rate, 4),
            profit_factor=round(profit_factor, 4) if profit_factor != float("inf") else profit_factor,
            net_pnl_usd=round(net_pnl, 2),
            max_drawdown_usd=round(max_dd, 2),
            expectancy_usd=round(expectancy, 2),
            filtered_counterfactuals=cf_count,
            counterfactual_win_rate=round(cf_win_rate, 4),
            counterfactual_net_pnl_usd=round(cf_net_pnl, 2),
            filter_value_added_usd=round(-cf_net_pnl, 2),
            trades_csv_path=trades_csv_path,
            counterfactuals_path=cf_path,
        )


def run_regime_ab_comparison(
    bars: list[Bar],
    base_settings: AppSettings,
    modes: tuple[RegimeMode, ...] = (
        RegimeMode.NONE,
        RegimeMode.EMA,
        RegimeMode.HTF_HA,
        RegimeMode.HTF_HA_EMA,
    ),
    run_prefix: str = "ab",
) -> dict[RegimeMode, BacktestMetrics]:
    """Run identical historical bars across multiple RegimeModes for A/B comparison."""
    from container import build_backtester

    results: dict[RegimeMode, BacktestMetrics] = {}
    for mode in modes:
        cloned = base_settings.model_copy(
            update={"regime": base_settings.regime.model_copy(update={"mode": mode})}
        )
        bt = build_backtester(cloned)
        results[mode] = bt.run(bars, run_id=f"{run_prefix}_{mode.value.lower()}")
    return results
