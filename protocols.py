"""Protocol interfaces, immutable domain models, and exact tick-math helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class Side(str, Enum):
    """Order / trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class FVGDirection(str, Enum):
    """Fair Value Gap imbalance direction."""

    BULLISH = "BULLISH"
    BEARISH = "BEARISH"


class RegimeState(str, Enum):
    """Directional/chop regime output consumed by the strategy engine."""

    ANY = "ANY"
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class RejectionReason(str, Enum):
    """Explicit reason why a raw FVG + Doji setup was not executed."""

    REGIME_NEUTRAL = "REGIME_NEUTRAL"
    REGIME_MISMATCH = "REGIME_MISMATCH"
    STOP_DISTANCE_BOUNDS = "STOP_DISTANCE_BOUNDS"
    OUTSIDE_SESSION_WINDOW = "OUTSIDE_SESSION_WINDOW"
    MAX_CONCURRENT_POSITIONS = "MAX_CONCURRENT_POSITIONS"
    DAILY_KILL_SWITCH = "DAILY_KILL_SWITCH"
    ZERO_CONTRACT_SIZE = "ZERO_CONTRACT_SIZE"
    CONFLICTING_FVG = "CONFLICTING_FVG"
    DOJI_DIRECTION_MISMATCH = "DOJI_DIRECTION_MISMATCH"
    STALE_FEED = "STALE_FEED"
    ENTRY_DRIFT_EXCEEDED = "ENTRY_DRIFT_EXCEEDED"


class ExitReason(str, Enum):
    """Reason an open trade or virtual counterfactual position exited."""

    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    BREAKEVEN_STOP = "BREAKEVEN_STOP"
    TRAILING_STOP = "TRAILING_STOP"
    REGIME_FLIP = "REGIME_FLIP"
    DAILY_LOSS_KILL = "DAILY_LOSS_KILL"
    AUTO_FLATTEN = "AUTO_FLATTEN"
    MANUAL = "MANUAL"
    END_OF_DATA = "END_OF_DATA"


# ---------------------------------------------------------------------------
# Exact Decimal tick arithmetic helpers
# ---------------------------------------------------------------------------


def to_ticks(price_delta: Decimal, tick_size: Decimal) -> int:
    """Convert an exact price delta to nearest integer ticks."""
    return int((price_delta / tick_size).to_integral_value(rounding=ROUND_HALF_UP))


def floor_tick(price: Decimal, tick_size: Decimal) -> Decimal:
    """Round price downward (floor) to the nearest valid tick increment."""
    steps = (price / tick_size).to_integral_value(rounding=ROUND_FLOOR)
    return steps * tick_size


def ceil_tick(price: Decimal, tick_size: Decimal) -> Decimal:
    """Round price upward (ceil) to the nearest valid tick increment."""
    steps = (price / tick_size).to_integral_value(rounding=ROUND_CEILING)
    return steps * tick_size


def round_tick(price: Decimal, tick_size: Decimal) -> Decimal:
    """Round price to the nearest valid tick increment."""
    steps = (price / tick_size).to_integral_value(rounding=ROUND_HALF_UP)
    return steps * tick_size


# ---------------------------------------------------------------------------
# Immutable domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Bar:
    """Raw OHLCV bar stamped with its close timestamp (timezone-aware)."""

    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int = 0
    symbol: str = ""

    @property
    def range_size(self) -> Decimal:
        """High-to-low range of the raw bar."""
        return self.high - self.low

    @property
    def body_size(self) -> Decimal:
        """Absolute open-to-close body size of the raw bar."""
        return abs(self.close - self.open)


@dataclass(frozen=True, slots=True)
class QuoteTick:
    """Real-time L1 best bid/offer (BBO) quote tick."""

    timestamp: datetime
    bid: Decimal
    ask: Decimal
    bid_size: int = 0
    ask_size: int = 0
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class TradeTick:
    """Real-time last-trade execution tick."""

    timestamp: datetime
    price: Decimal
    size: int = 1
    symbol: str = ""


MarketEvent = Bar | QuoteTick | TradeTick


@dataclass(frozen=True, slots=True)
class FVGZone:
    """Active Fair Value Gap zone tracked on raw LTF candles."""

    fvg_id: str
    direction: FVGDirection
    bottom: Decimal
    top: Decimal
    created_idx: int
    created_at: datetime

    @property
    def size(self) -> Decimal:
        """Raw price height of the FVG imbalance zone."""
        return self.top - self.bottom


@dataclass(frozen=True, slots=True)
class RegimeSnapshot:
    """Sanitized regime state without exposing synthetic Heikin-Ashi OHLC prices."""

    state: RegimeState
    timestamp: datetime | None = None
    ha_body_ratio: float | None = None
    ha_upper_wick_ratio: float | None = None
    ha_lower_wick_ratio: float | None = None
    ema_value: Decimal | None = None
    htf_bars_seen: int = 0
    warmed_up: bool = True


@dataclass(frozen=True, slots=True)
class TradeSignal:
    """Executable trade signal calculated strictly from raw LTF prices."""

    signal_id: str
    timestamp: datetime
    symbol: str
    side: Side
    signal_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    stop_distance_ticks: int
    fvg_id: str
    fvg_bottom: Decimal
    fvg_top: Decimal
    fvg_age_bars: int
    doji_body_ratio: float
    regime_snapshot: RegimeSnapshot


@dataclass(frozen=True, slots=True)
class RejectedCandidate:
    """Raw FVG + Doji setup rejected by a regime, strategy, or risk guardrail."""

    signal: TradeSignal
    reason: RejectionReason
    details: str = ""


@dataclass(frozen=True, slots=True)
class StrategyEvaluation:
    """Result of evaluating one closed raw LTF bar."""

    signal: TradeSignal | None = None
    rejected: tuple[RejectedCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class BracketOrder:
    """OCO bracket order submitted to a BrokerProtocol implementation."""

    order_id: str
    signal_id: str
    symbol: str
    side: Side
    quantity: int
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    submitted_at: datetime


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Execution fill event emitted by a paper or live broker."""

    order_id: str
    symbol: str
    side: Side
    quantity: int
    fill_price: Decimal
    timestamp: datetime
    commission_usd: float
    is_exit: bool = False
    exit_reason: ExitReason | None = None
    realized_pnl_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class Position:
    """Active open futures position tracked by a broker."""

    symbol: str
    side: Side
    quantity: int
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    opened_at: datetime
    order_id: str
    initial_stop_loss: Decimal | None = None
    breakeven_armed: bool = False
    trailing_armed: bool = False
    highest_favorable_price: Decimal | None = None


@dataclass(frozen=True, slots=True)
class CounterfactualRecord:
    """Resolved virtual outcome of a rejected FVG + Doji setup for filter analysis."""

    signal_id: str
    fvg_id: str
    symbol: str
    side: Side
    rejection_reason: RejectionReason
    rejection_details: str
    signal_timestamp: datetime
    entry_timestamp: datetime
    exit_timestamp: datetime
    signal_price: Decimal
    hypothetical_entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    exit_price: Decimal
    exit_reason: ExitReason
    regime_state: RegimeState
    ha_body_ratio: float | None
    ha_upper_wick_ratio: float | None
    ha_lower_wick_ratio: float | None
    fvg_size_ticks: int
    fvg_age_bars: int
    doji_body_ratio: float
    stop_distance_ticks: int
    hypothetical_pnl_ticks: int
    hypothetical_net_pnl_usd: float
    mfe_ticks: int
    mae_ticks: int
    bars_held: int


# ---------------------------------------------------------------------------
# Dependency Injection Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ClockProtocol(Protocol):
    """Time source protocol to prevent direct datetime.now() calls in domain code."""

    def now(self) -> datetime:
        """Return current timezone-aware UTC timestamp."""
        ...


@runtime_checkable
class EventLoggerProtocol(Protocol):
    """Structured event sink protocol."""

    def log(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        """Record a structured event."""
        ...

    def close(self) -> None:
        """Flush and release any open file handles."""
        ...


@runtime_checkable
class BarAggregatorProtocol(Protocol):
    """Rolls raw LTF bars into clock-aligned closed HTF bars with zero lookahead."""

    def update(self, ltf_bar: Bar) -> Bar | None:
        """Ingest one closed LTF bar and emit a closed HTF bar only upon HTF period close."""
        ...

    def reset(self) -> None:
        """Clear partial HTF bar accumulator state."""
        ...


@runtime_checkable
class RegimeFilterProtocol(Protocol):
    """Pluggable directional/chop regime filter."""

    def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Update any LTF indicator state and return current regime snapshot."""
        ...

    def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Update HTF indicator/Heikin-Ashi state on a newly closed HTF bar."""
        ...

    def current_snapshot(self) -> RegimeSnapshot:
        """Return the latest sanitized regime snapshot."""
        ...

    def reset(self) -> None:
        """Reset all stateful regime accumulators."""
        ...


@runtime_checkable
class StrategyProtocol(Protocol):
    """Raw-LTF FVG + Doji strategy state machine."""

    def on_bar(self, bar: Bar, regime: RegimeSnapshot) -> StrategyEvaluation:
        """Evaluate one closed raw LTF bar against active FVGs and regime state."""
        ...

    def active_fvgs(self) -> tuple[FVGZone, ...]:
        """Return currently tracked active FVG zones."""
        ...

    def reset(self) -> None:
        """Clear strategy bar history and active FVGs."""
        ...


@runtime_checkable
class RiskManagerProtocol(Protocol):
    """Pre-trade guardrail validator and position sizer."""

    def evaluate_signal(
        self,
        signal: TradeSignal,
        open_positions: int,
        daily_realized_pnl_usd: float,
        daily_unrealized_pnl_usd: float,
        consecutive_losses: int,
        now: datetime,
    ) -> tuple[int, RejectionReason | None, str]:
        """Validate a signal and return (contracts, rejection_reason, details)."""
        ...

    def is_in_session(self, now: datetime) -> bool:
        """Return True if timestamp falls inside the allowed RTH entry window."""
        ...

    def should_flatten(self, now: datetime) -> bool:
        """Return True if timestamp is at or past the daily auto-flatten cutoff."""
        ...

    def is_halted(
        self,
        daily_realized_pnl_usd: float,
        daily_unrealized_pnl_usd: float,
        consecutive_losses: int,
    ) -> bool:
        """Return True if the daily loss or consecutive-loss kill-switch is tripped."""
        ...


@runtime_checkable
class BrokerProtocol(Protocol):
    """Execution adapter protocol implemented by PaperBroker and SchwabBrokerAdapter."""

    def submit_bracket(self, order: BracketOrder) -> str:
        """Submit an entry + OCO bracket order and return broker order ID."""
        ...

    def cancel_all_orders(self) -> int:
        """Cancel all working orders and return the cancelled count."""
        ...

    def flatten_all(
        self,
        timestamp: datetime,
        reason: ExitReason = ExitReason.AUTO_FLATTEN,
    ) -> list[FillEvent]:
        """Cancel working orders and market-flatten all open positions."""
        ...

    def open_positions(self) -> list[Position]:
        """Return currently open positions."""
        ...

    def account_equity_usd(self) -> float:
        """Return total account equity in USD (opening balance + cumulative realized + unrealized)."""
        ...

    def daily_realized_pnl_usd(self) -> float:
        """Return realized daily PnL in USD net of commissions."""
        ...

    def daily_unrealized_pnl_usd(self) -> float:
        """Return live mark-to-market unrealized PnL in USD."""
        ...

    def consecutive_losses(self) -> int:
        """Return count of consecutive losing closed trades in the current session."""
        ...

    def on_quote(self, quote: QuoteTick) -> list[FillEvent]:
        """Process a real-time L1 BBO quote tick and return any resulting fills."""
        ...

    def on_trade(self, trade: TradeTick) -> list[FillEvent]:
        """Process a real-time trade tick and return any resulting fills."""
        ...

    def on_bar(self, bar: Bar) -> list[FillEvent]:
        """Process a closed raw LTF bar (used in backtests/fallback) and return fills."""
        ...

    def reset_daily_stats(self) -> None:
        """Reset session-scoped PnL and consecutive-loss counters on new trading day."""
        ...


@runtime_checkable
class MarketDataFeedProtocol(Protocol):
    """Async market data stream protocol (Schwab WebSocket or Historical File replay)."""

    async def connect(self) -> None:
        """Open connection or data source."""
        ...

    async def disconnect(self) -> None:
        """Gracefully close connection or data source."""
        ...

    async def fetch_warmup_bars(self, count: int) -> list[Bar]:
        """Fetch recent closed raw LTF bars for HTF/EMA warmup."""
        ...

    def stream(self) -> AsyncIterator[MarketEvent]:
        """Yield chronological Bar, QuoteTick, and TradeTick market events."""
        ...


@runtime_checkable
class CounterfactualStoreProtocol(Protocol):
    """Persistence adapter for resolved counterfactual trade datasets."""

    def save(
        self,
        records: list[CounterfactualRecord],
        trading_date: date | None = None,
        run_id: str | None = None,
    ) -> Path | None:
        """Persist counterfactual records to storage and return output path if written."""
        ...


@runtime_checkable
class CounterfactualTrackerProtocol(Protocol):
    """Shadow-trade simulator for rejected FVG + Doji candidates."""

    def record_rejection(self, candidate: RejectedCandidate) -> None:
        """Register a rejected candidate for bar-by-bar virtual OCO tracking."""
        ...

    def on_bar(self, bar: Bar, should_flatten: bool = False) -> list[CounterfactualRecord]:
        """Advance open shadow brackets against one closed raw LTF bar."""
        ...

    def flush(self, run_id: str | None = None) -> Path | None:
        """Persist buffered resolved counterfactual records via CounterfactualStoreProtocol."""
        ...

    def resolved_records(self) -> list[CounterfactualRecord]:
        """Return all resolved counterfactual records accumulated so far."""
        ...

    def reset(self) -> None:
        """Reset active and resolved shadow records."""
        ...
