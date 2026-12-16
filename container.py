"""Composition root wiring concrete Schwab/paper adapters into domain protocols via DI."""

from __future__ import annotations

from typing import Any

from backtester import Backtester
from broker import PaperBroker, SchwabBrokerAdapter
from config import AppSettings, ExecutionMode
from counterfactual import CounterfactualTracker, NullCounterfactualTracker
from infrastructure import (
    FileCounterfactualStore,
    InMemoryEventLogger,
    JsonlEventLogger,
    SimulatedClock,
    SystemClock,
)
from market_data import SchwabMarketDataFeed
from protocols import (
    BrokerProtocol,
    CounterfactualStoreProtocol,
    CounterfactualTrackerProtocol,
    EventLoggerProtocol,
)
from regime import BarAggregator, create_regime_filter
from risk_manager import RiskManager
from schwab_auth import build_schwab_auth_callback
from strategy import FVGDojiEngine


def validate_runtime_safety(settings: AppSettings) -> None:
    """Enforce no-mock-data policy and explicit live-trading safety gates for Schwab."""
    if not settings.credentials.has_credentials():
        raise PermissionError(
            "Missing Schwab credentials (SCHWAB_APP_KEY / SCHWAB_APP_SECRET). "
            "Runtime paper and live modes require real-time Schwab OAuth credentials with no mock fallback."
        )

    if settings.broker.execution_mode == ExecutionMode.LIVE:
        if not settings.broker.live_trading_confirmed:
            raise PermissionError(
                "Live trading blocked: set broker.live_trading_confirmed = true to enable SchwabBrokerAdapter."
            )


def _create_schwab_client(
    settings: AppSettings,
    event_logger: EventLoggerProtocol | None = None,
) -> Any:
    """Instantiate a single shared schwabdev.Client session from .env credentials."""
    try:
        import schwabdev
    except ImportError as exc:
        raise ImportError(
            "schwabdev>=3.0.0 is required for real-time Schwab WebSocket connections. "
            "Install with: pip install schwabdev"
        ) from exc

    creds = settings.credentials
    callback_url = creds.schwab_callback_url.strip() or settings.broker.callback_url
    tokens_db = str(creds.resolved_tokens_db(settings.broker.tokens_db))
    call_on_auth = (
        build_schwab_auth_callback(
            credentials=creds,
            broker_config=settings.broker,
            logging_config=settings.logging,
            event_logger=event_logger,
        )
        if creds.has_auto_auth_credentials()
        else None
    )

    return schwabdev.Client(
        app_key=creds.schwab_app_key,
        app_secret=creds.schwab_app_secret.get_secret_value(),
        callback_url=callback_url,
        tokens_db=tokens_db,
        call_on_auth=call_on_auth,
    )


def build_runtime_app(
    settings: AppSettings,
    schwab_client: Any | None = None,
    event_logger: EventLoggerProtocol | None = None,
    counterfactual_store: CounterfactualStoreProtocol | None = None,
) -> Any:
    """Assemble TradingOrchestrator for real-time Schwab paper or live execution."""
    from main import TradingOrchestrator

    validate_runtime_safety(settings)

    clock = SystemClock()
    logger = event_logger or JsonlEventLogger(config=settings.logging, clock=clock)
    client = (
        schwab_client
        if schwab_client is not None
        else _create_schwab_client(settings, event_logger=logger)
    )

    feed = SchwabMarketDataFeed(
        schwab_client=client,
        contract_config=settings.contract,
        strategy_config=settings.strategy,
        broker_config=settings.broker,
        clock=clock,
        logger=logger,
        tz_name=settings.risk.timezone,
    )

    broker: BrokerProtocol
    if settings.broker.execution_mode == ExecutionMode.LIVE:
        broker = SchwabBrokerAdapter(
            schwab_client=client,
            contract_config=settings.contract,
            broker_config=settings.broker,
            clock=clock,
            account_id=settings.credentials.schwab_account_id,
            logger=logger,
            symbol_resolver=lambda: feed.resolved_symbol,
        )
    else:
        broker = PaperBroker(
            contract_config=settings.contract,
            broker_config=settings.broker,
            clock=clock,
            logger=logger,
            exit_config=settings.exit,
        )

    aggregators = {
        root: BarAggregator(
            ltf_minutes=settings.strategy.ltf_minutes,
            htf_minutes=settings.regime.htf_minutes,
            tz_name=settings.risk.timezone,
        )
        for root in settings.contract.symbol
    }
    regime_filters = {
        root: create_regime_filter(settings.regime, logger=logger)
        for root in settings.contract.symbol
    }
    strategies = {
        root: FVGDojiEngine(
            strategy_config=settings.strategy,
            contract_config=settings.contract,
            logger=logger,
            symbol=root,
        )
        for root in settings.contract.symbol
    }
    primary_root = settings.contract.active_root
    aggregator = aggregators[primary_root]
    regime_filter = regime_filters[primary_root]
    strategy = strategies[primary_root]

    risk_manager = RiskManager(
        risk_config=settings.risk,
        contract_config=settings.contract,
        clock=clock,
        logger=logger,
    )

    cf_tracker: CounterfactualTrackerProtocol
    if settings.counterfactual.enabled:
        store = counterfactual_store or FileCounterfactualStore(
            config=settings.counterfactual,
            logging_config=settings.logging,
            clock=clock,
        )
        cf_tracker = CounterfactualTracker(
            store=store,
            contract_config=settings.contract,
            clock=clock,
            logging_config=settings.logging,
            logger=logger,
        )
    else:
        cf_tracker = NullCounterfactualTracker()

    return TradingOrchestrator(
        settings=settings,
        feed=feed,
        aggregator=aggregator,
        regime_filter=regime_filter,
        strategy=strategy,
        risk_manager=risk_manager,
        broker=broker,
        counterfactual_tracker=cf_tracker,
        clock=clock,
        logger=logger,
        aggregators=aggregators,
        regime_filters=regime_filters,
        strategies=strategies,
    )


def build_backtester(
    settings: AppSettings,
    event_logger: EventLoggerProtocol | None = None,
    counterfactual_store: CounterfactualStoreProtocol | None = None,
    fill_on_close: bool = False,
) -> Backtester:
    """Assemble an event-driven Backtester sharing exact production domain components."""
    clock = SimulatedClock()
    logger = event_logger or InMemoryEventLogger(clock=clock)

    aggregator = BarAggregator(
        ltf_minutes=settings.strategy.ltf_minutes,
        htf_minutes=settings.regime.htf_minutes,
        tz_name=settings.risk.timezone,
    )
    regime_filter = create_regime_filter(settings.regime, logger=logger)
    strategy = FVGDojiEngine(
        strategy_config=settings.strategy,
        contract_config=settings.contract,
        logger=logger,
    )
    risk_manager = RiskManager(
        risk_config=settings.risk,
        contract_config=settings.contract,
        clock=clock,
        logger=logger,
    )
    broker = PaperBroker(
        contract_config=settings.contract,
        broker_config=settings.broker.model_copy(update={"simulated_latency_ms": 0}),
        clock=clock,
        logger=logger,
        fill_on_close=fill_on_close,
        exit_config=settings.exit,
    )

    cf_tracker: CounterfactualTrackerProtocol
    if settings.counterfactual.enabled:
        store = counterfactual_store or FileCounterfactualStore(
            config=settings.counterfactual,
            logging_config=settings.logging,
            clock=clock,
        )
        cf_tracker = CounterfactualTracker(
            store=store,
            contract_config=settings.contract,
            clock=clock,
            logging_config=settings.logging,
            logger=logger,
            fill_on_close=fill_on_close,
        )
    else:
        cf_tracker = NullCounterfactualTracker()

    return Backtester(
        settings=settings,
        aggregator=aggregator,
        regime_filter=regime_filter,
        strategy=strategy,
        risk_manager=risk_manager,
        broker=broker,
        counterfactual_tracker=cf_tracker,
        clock=clock,
        logger=logger,
    )
