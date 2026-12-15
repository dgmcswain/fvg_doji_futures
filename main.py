"""Thin CLI entry point and DI-driven async TradingOrchestrator."""

from __future__ import annotations

import argparse
import asyncio
from datetime import date, datetime
from pathlib import Path

from backtester import run_regime_ab_comparison
from config import AppSettings, extract_root_symbol, load_settings
from container import build_backtester, build_runtime_app
from infrastructure import compute_trading_date_et
from market_data import HistoricalFileDataFeed
from protocols import (
    Bar,
    BarAggregatorProtocol,
    BracketOrder,
    BrokerProtocol,
    ClockProtocol,
    CounterfactualTrackerProtocol,
    EventLoggerProtocol,
    ExitReason,
    MarketDataFeedProtocol,
    MarketEvent,
    QuoteTick,
    RegimeFilterProtocol,
    RegimeSnapshot,
    RegimeState,
    RejectedCandidate,
    RejectionReason,
    RiskManagerProtocol,
    Side,
    StrategyProtocol,
    TradeTick,
)


class TradingOrchestrator:
    """Async event loop coordinating real-time ticks/bars, regime, strategy, risk, and broker."""

    def __init__(
        self,
        settings: AppSettings,
        feed: MarketDataFeedProtocol,
        aggregator: BarAggregatorProtocol,
        regime_filter: RegimeFilterProtocol,
        strategy: StrategyProtocol,
        risk_manager: RiskManagerProtocol,
        broker: BrokerProtocol,
        counterfactual_tracker: CounterfactualTrackerProtocol,
        clock: ClockProtocol,
        logger: EventLoggerProtocol,
    ) -> None:
        self._settings = settings
        self._feed = feed
        self._aggregator = aggregator
        self._regime_filter = regime_filter
        self._strategy = strategy
        self._risk_manager = risk_manager
        self._broker = broker
        self._counterfactuals = counterfactual_tracker
        self._clock = clock
        self._logger = logger

        self._order_seq: int = 0
        self._current_trading_date: date | None = None
        self._last_live_tick_ts: datetime | None = None

    def is_feed_stale(self, now: datetime) -> bool:
        """Return True if live tick/quote feed has exceeded max_quote_staleness_sec."""
        if self._last_live_tick_ts is None:
            return False
        elapsed = (now - self._last_live_tick_ts).total_seconds()
        return elapsed > self._settings.broker.max_quote_staleness_sec

    def warmup_with_bars(self, bars: list[Bar]) -> None:
        """Seed HTF aggregator and regime filter with historical warmup bars without trading."""
        for bar in bars:
            closed_htf = self._aggregator.update(bar)
            if closed_htf is not None:
                self._regime_filter.on_htf_bar(closed_htf)
            self._regime_filter.on_ltf_bar(bar)

    def _matches_active_symbol(self, symbol: str) -> bool:
        if not symbol:
            return True
        root = extract_root_symbol(symbol, self._settings.contract.symbol.keys())
        return root == self._settings.contract.active_root

    def _check_hard_daily_loss_flatten(self, ts: datetime) -> None:
        if not self._settings.exit.hard_daily_loss_flatten:
            return
        if not self._broker.open_positions():
            return
        total_pnl = self._broker.daily_realized_pnl_usd() + self._broker.daily_unrealized_pnl_usd()
        if total_pnl <= -self._settings.risk.max_daily_loss_usd:
            self._broker.flatten_all(ts, ExitReason.DAILY_LOSS_KILL)
            self._logger.log(
                "daily_loss_kill_flatten",
                {"total_pnl_usd": round(total_pnl, 2), "limit_usd": self._settings.risk.max_daily_loss_usd},
                timestamp=ts,
            )

    def _should_exit_for_regime(self, regime: RegimeSnapshot) -> bool:
        if not self._settings.exit.exit_on_regime_flip or not regime.warmed_up:
            return False
        for pos in self._broker.open_positions():
            if pos.side == Side.BUY and (
                regime.state == RegimeState.BEARISH
                or (self._settings.exit.exit_on_regime_neutral and regime.state == RegimeState.NEUTRAL)
            ):
                return True
            if pos.side == Side.SELL and (
                regime.state == RegimeState.BULLISH
                or (self._settings.exit.exit_on_regime_neutral and regime.state == RegimeState.NEUTRAL)
            ):
                return True
        return False

    def handle_event(self, event: MarketEvent) -> None:
        """Synchronously process one chronological QuoteTick, TradeTick, or closed Bar."""
        if not self._matches_active_symbol(event.symbol):
            return

        if isinstance(event, QuoteTick):
            self._last_live_tick_ts = event.timestamp
            self._broker.on_quote(event)
            self._check_hard_daily_loss_flatten(event.timestamp)
            return

        if isinstance(event, TradeTick):
            self._last_live_tick_ts = event.timestamp
            self._broker.on_trade(event)
            self._check_hard_daily_loss_flatten(event.timestamp)
            return

        if isinstance(event, Bar):
            self._handle_closed_bar(event)

    def _handle_closed_bar(self, bar: Bar) -> None:
        trading_date = compute_trading_date_et(
            bar.timestamp,
            tz_name=self._settings.logging.timezone,
            rollover_time_et=self._settings.logging.rollover_time_et,
        )
        if self._current_trading_date is not None and trading_date != self._current_trading_date:
            self._counterfactuals.flush()
            self._broker.reset_daily_stats()
        self._current_trading_date = trading_date

        should_flatten = self._risk_manager.should_flatten(bar.timestamp)
        self._counterfactuals.on_bar(bar, should_flatten=should_flatten)

        if should_flatten and self._broker.open_positions():
            self._broker.flatten_all(bar.timestamp, ExitReason.AUTO_FLATTEN)
            self._counterfactuals.flush()

        # Zero-lookahead HTF rollup & regime update
        closed_htf = self._aggregator.update(bar)
        if closed_htf is not None:
            self._regime_filter.on_htf_bar(closed_htf)
        regime_snapshot = self._regime_filter.on_ltf_bar(bar)

        # Dynamic exit checks: hard daily-loss flatten & HTF regime-flip exit
        self._check_hard_daily_loss_flatten(bar.timestamp)
        if self._should_exit_for_regime(regime_snapshot):
            self._broker.flatten_all(bar.timestamp, ExitReason.REGIME_FLIP)
            self._logger.log(
                "regime_flip_exit",
                {"regime_state": regime_snapshot.state.value},
                timestamp=bar.timestamp,
            )

        # Evaluate raw-LTF FVG + Doji state machine
        evaluation = self._strategy.on_bar(bar, regime_snapshot)

        for rejected in evaluation.rejected:
            self._counterfactuals.record_rejection(rejected)

        if evaluation.signal is None:
            return

        # Feed staleness protection before new entries
        if self.is_feed_stale(self._clock.now()):
            details = f"feed stale > {self._settings.broker.max_quote_staleness_sec}s"
            self._logger.log(
                "signal_rejected",
                {
                    "signal_id": evaluation.signal.signal_id,
                    "fvg_id": evaluation.signal.fvg_id,
                    "reason": RejectionReason.STALE_FEED.value,
                    "details": details,
                },
                timestamp=bar.timestamp,
            )
            self._counterfactuals.record_rejection(
                RejectedCandidate(
                    signal=evaluation.signal,
                    reason=RejectionReason.STALE_FEED,
                    details=details,
                )
            )
            return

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
            return

        self._order_seq += 1
        order = BracketOrder(
            order_id=f"ORD-{self._order_seq:06d}",
            signal_id=evaluation.signal.signal_id,
            symbol=evaluation.signal.symbol,
            side=evaluation.signal.side,
            quantity=qty,
            entry_price=evaluation.signal.signal_price,
            stop_loss=evaluation.signal.stop_loss,
            take_profit=evaluation.signal.take_profit,
            submitted_at=self._clock.now(),
        )
        self._broker.submit_bracket(order)

    async def run(self) -> None:
        """Connect to real-time WebSocket feed, seed HTF warmup bars, and process stream."""
        await self._feed.connect()
        try:
            ratio = max(1, self._settings.regime.htf_minutes // self._settings.strategy.ltf_minutes)
            warmup_ltf_bars = max(
                self._settings.regime.ha_warmup_bars * ratio,
                self._settings.regime.ema_filter_period,
            )
            warmup_bars = await self._feed.fetch_warmup_bars(warmup_ltf_bars)
            self.warmup_with_bars(warmup_bars)

            async for event in self._feed.stream():
                self.handle_event(event)
        finally:
            self._counterfactuals.flush()
            await self._feed.disconnect()
            self._logger.close()


def cli() -> None:
    """Command-line entry point for real-time trading, backtesting, and regime A/B sweeps."""
    parser = argparse.ArgumentParser(description="Automated FVG + Doji Futures Trading Bot")
    parser.add_argument("--config", type=Path, default=Path("config.toml"), help="Path to TOML config")
    parser.add_argument(
        "--mode",
        choices=("run", "backtest", "ab", "dashboard"),
        default="run",
        help="Execution mode: real-time 'run', historical 'backtest', regime 'ab', or web 'dashboard'",
    )
    parser.add_argument("--data", type=Path, default=None, help="Historical CSV/Parquet path for backtest/ab")
    parser.add_argument("--symbol", type=str, default=None, help="Override active_symbol from [contract.symbol]")
    parser.add_argument("--run-id", type=str, default=None, help="Optional output run identifier")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Dashboard bind host")
    parser.add_argument("--port", type=int, default=16780, help="Dashboard bind port")
    args = parser.parse_args()

    if args.mode == "dashboard":
        from dashboard.app import create_app

        app = create_app(config_path=args.config)
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
        return

    settings = load_settings(toml_path=args.config)
    if args.symbol:
        updated_contract = settings.contract.model_copy(update={"active_symbol": args.symbol})
        updated_contract = updated_contract.model_validate(updated_contract.model_dump())
        settings = settings.model_copy(update={"contract": updated_contract})

    if args.mode == "run":
        app = build_runtime_app(settings)
        asyncio.run(app.run())
        return

    if args.data is None:
        raise SystemExit("--data <path/to/bars.csv|parquet> is required for backtest and ab modes")

    feed = HistoricalFileDataFeed(args.data, symbol=settings.contract.active_symbol)
    bars = feed.load_bars()

    if args.mode == "backtest":
        bt = build_backtester(settings)
        metrics = bt.run(bars, run_id=args.run_id)
        print(metrics)
    else:
        results = run_regime_ab_comparison(bars, settings, run_prefix=args.run_id or "ab")
        for mode, metrics in results.items():
            print(f"{mode.value}: {metrics}")


if __name__ == "__main__":
    cli()
