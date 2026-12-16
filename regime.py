"""HTF/LTF zero-lookahead bar aggregation and Heikin-Ashi / EMA regime filters."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

from config import RegimeConfig, RegimeMode
from protocols import (
    Bar,
    EventLoggerProtocol,
    RegimeFilterProtocol,
    RegimeSnapshot,
    RegimeState,
)


class BarAggregator:
    """Rolls raw LTF bars into clock-aligned HTF bars with zero lookahead bias.

    An LTF bar stamped at close time ``t`` belongs to the HTF period containing
    ``(t - ltf_minutes, t]``. A completed HTF bar is emitted ONLY when the HTF
    period closes (``t == bucket_close``) or when a subsequent LTF bar opens a
    newer HTF bucket (handling gaps without ever leaking partial HTF state).
    """

    def __init__(
        self,
        ltf_minutes: int,
        htf_minutes: int,
        tz_name: str = "America/New_York",
    ) -> None:
        if htf_minutes < ltf_minutes or htf_minutes % ltf_minutes != 0:
            raise ValueError("htf_minutes must be an integer multiple >= ltf_minutes")
        self._ltf_delta = timedelta(minutes=ltf_minutes)
        self._htf_minutes = htf_minutes
        self._htf_delta = timedelta(minutes=htf_minutes)
        self._tz = ZoneInfo(tz_name)

        self._bucket_close: datetime | None = None
        self._open: Decimal | None = None
        self._high: Decimal | None = None
        self._low: Decimal | None = None
        self._close: Decimal | None = None
        self._volume: int = 0
        self._symbol: str = ""

    def _compute_bucket_close(self, ltf_close_ts: datetime) -> datetime:
        aware = (
            ltf_close_ts
            if ltf_close_ts.tzinfo is not None
            else ltf_close_ts.replace(tzinfo=timezone.utc)
        )
        local_close = aware.astimezone(self._tz)
        local_open = local_close - self._ltf_delta
        minutes_since_midnight = local_open.hour * 60 + local_open.minute
        bucket_start_min = (minutes_since_midnight // self._htf_minutes) * self._htf_minutes
        day_start = local_open.replace(hour=0, minute=0, second=0, microsecond=0)
        bucket_open = day_start + timedelta(minutes=bucket_start_min)
        bucket_close = bucket_open + self._htf_delta
        return bucket_close.astimezone(aware.tzinfo)

    def _flush_current(self) -> Bar:
        assert self._bucket_close is not None
        assert self._open is not None
        assert self._high is not None
        assert self._low is not None
        assert self._close is not None
        bar = Bar(
            timestamp=self._bucket_close,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
            symbol=self._symbol,
        )
        self.reset()
        return bar

    def update(self, ltf_bar: Bar) -> Bar | None:
        """Consume a closed raw LTF bar and emit a closed HTF bar when complete."""
        if self._htf_minutes == int(self._ltf_delta.total_seconds() // 60):
            return ltf_bar

        target_close = self._compute_bucket_close(ltf_bar.timestamp)
        emitted: Bar | None = None

        # If a gap jumped past the previous bucket close, finalize the prior bucket first.
        if self._bucket_close is not None and target_close > self._bucket_close:
            emitted = self._flush_current()

        if self._bucket_close is None:
            self._bucket_close = target_close
            self._open = ltf_bar.open
            self._high = ltf_bar.high
            self._low = ltf_bar.low
            self._close = ltf_bar.close
            self._volume = ltf_bar.volume
            self._symbol = ltf_bar.symbol
        else:
            assert self._high is not None and self._low is not None
            self._high = max(self._high, ltf_bar.high)
            self._low = min(self._low, ltf_bar.low)
            self._close = ltf_bar.close
            self._volume += ltf_bar.volume

        # Emit immediately when this LTF bar completes the HTF bucket boundary.
        if ltf_bar.timestamp >= self._bucket_close:
            emitted = self._flush_current()

        return emitted

    def reset(self) -> None:
        """Reset any in-progress HTF bar accumulator."""
        self._bucket_close = None
        self._open = None
        self._high = None
        self._low = None
        self._close = None
        self._volume = 0
        self._symbol = ""


class NullRegimeFilter:
    """Pass-through regime filter emitting RegimeState.ANY."""

    def __init__(self) -> None:
        self._snapshot = RegimeSnapshot(state=RegimeState.ANY, warmed_up=True)

    def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Return permissive ANY snapshot."""
        self._snapshot = RegimeSnapshot(state=RegimeState.ANY, timestamp=bar.timestamp, warmed_up=True)
        return self._snapshot

    def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Return permissive ANY snapshot."""
        return self._snapshot

    def current_snapshot(self) -> RegimeSnapshot:
        """Return latest regime snapshot."""
        return self._snapshot

    def reset(self) -> None:
        """Reset snapshot."""
        self._snapshot = RegimeSnapshot(state=RegimeState.ANY, warmed_up=True)


class EmaRegimeFilter:
    """Raw-price Exponential Moving Average directional filter."""

    def __init__(
        self,
        period: int = 50,
        timeframe: Literal["LTF", "HTF"] = "LTF",
        logger: EventLoggerProtocol | None = None,
    ) -> None:
        if period < 2:
            raise ValueError("EMA period must be >= 2")
        self._period = period
        self._timeframe = timeframe
        self._alpha = Decimal("2") / Decimal(str(period + 1))
        self._logger = logger
        self._ema: Decimal | None = None
        self._bars_seen: int = 0
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)

    def _update_ema(self, bar: Bar) -> RegimeSnapshot:
        prev_state = self._snapshot.state
        self._bars_seen += 1
        if self._ema is None:
            self._ema = bar.close
        else:
            self._ema = (bar.close * self._alpha) + (self._ema * (Decimal("1") - self._alpha))

        warmed = self._bars_seen >= self._period
        if not warmed:
            state = RegimeState.NEUTRAL
        elif bar.close > self._ema:
            state = RegimeState.BULLISH
        elif bar.close < self._ema:
            state = RegimeState.BEARISH
        else:
            state = RegimeState.NEUTRAL

        self._snapshot = RegimeSnapshot(
            state=state,
            timestamp=bar.timestamp,
            ema_value=self._ema,
            htf_bars_seen=self._bars_seen if self._timeframe == "HTF" else 0,
            warmed_up=warmed,
        )
        if self._logger is not None and state != prev_state:
            self._logger.log(
                "regime_transition",
                {
                    "symbol": bar.symbol,
                    "source": f"EMA_{self._timeframe}",
                    "from_state": prev_state.value,
                    "to_state": state.value,
                    "ema_value": self._ema,
                },
                timestamp=bar.timestamp,
            )
        return self._snapshot

    def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Update EMA on LTF close if configured for LTF."""
        if self._timeframe == "LTF":
            return self._update_ema(bar)
        return self._snapshot

    def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Update EMA on HTF close if configured for HTF."""
        if self._timeframe == "HTF":
            return self._update_ema(bar)
        return self._snapshot

    def current_snapshot(self) -> RegimeSnapshot:
        """Return current EMA regime snapshot."""
        return self._snapshot

    def reset(self) -> None:
        """Reset EMA accumulator."""
        self._ema = None
        self._bars_seen = 0
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)


class HeikinAshiRegimeFilter:
    """HTF Heikin-Ashi 3-state regime classifier with strict HA price isolation.

    Heikin-Ashi synthetic OHLC prices are strictly encapsulated inside this class
    and NEVER returned or leaked to strategy, FVG, Doji, or order-pricing logic.
    Only sanitized RegimeState and dimensionless body/wick ratios are emitted.
    """

    def __init__(
        self,
        warmup_bars: int = 20,
        confirm_bars: int = 1,
        min_body_ratio: float = 0.35,
        max_opposing_wick_ratio: float = 0.25,
        logger: EventLoggerProtocol | None = None,
    ) -> None:
        self._warmup_bars = warmup_bars
        self._confirm_bars = confirm_bars
        self._min_body_ratio = min_body_ratio
        self._max_opposing_wick_ratio = max_opposing_wick_ratio
        self._logger = logger

        # Encapsulated synthetic HA state — never exposed externally.
        self._prev_ha_open: Decimal | None = None
        self._prev_ha_close: Decimal | None = None
        self._htf_bars_seen: int = 0
        self._consec_bull: int = 0
        self._consec_bear: int = 0
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)

    def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
        """HTF HA only transitions on closed HTF bars; return current snapshot unchanged."""
        return self._snapshot

    def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Update recursive HA candle from a closed raw HTF bar and classify regime."""
        prev_state = self._snapshot.state
        self._htf_bars_seen += 1

        ha_close = (bar.open + bar.high + bar.low + bar.close) / Decimal("4")
        if self._prev_ha_open is None or self._prev_ha_close is None:
            ha_open = (bar.open + bar.close) / Decimal("2")
        else:
            ha_open = (self._prev_ha_open + self._prev_ha_close) / Decimal("2")

        ha_high = max(bar.high, ha_open, ha_close)
        ha_low = min(bar.low, ha_open, ha_close)

        self._prev_ha_open = ha_open
        self._prev_ha_close = ha_close

        if ha_close > ha_open:
            self._consec_bull += 1
            self._consec_bear = 0
        elif ha_close < ha_open:
            self._consec_bear += 1
            self._consec_bull = 0
        else:
            self._consec_bull = 0
            self._consec_bear = 0

        ha_range = ha_high - ha_low
        if ha_range <= Decimal("0"):
            body_ratio = 0.0
            upper_wick_ratio = 0.0
            lower_wick_ratio = 0.0
            state = RegimeState.NEUTRAL
        else:
            ha_body = abs(ha_close - ha_open)
            body_ratio = float(ha_body / ha_range)
            upper_wick_ratio = float((ha_high - max(ha_open, ha_close)) / ha_range)
            lower_wick_ratio = float((min(ha_open, ha_close) - ha_low) / ha_range)

            warmed = self._htf_bars_seen >= self._warmup_bars
            if not warmed:
                state = RegimeState.NEUTRAL
            elif (
                ha_close > ha_open
                and self._consec_bull >= self._confirm_bars
                and body_ratio >= self._min_body_ratio
                and lower_wick_ratio <= self._max_opposing_wick_ratio
            ):
                state = RegimeState.BULLISH
            elif (
                ha_close < ha_open
                and self._consec_bear >= self._confirm_bars
                and body_ratio >= self._min_body_ratio
                and upper_wick_ratio <= self._max_opposing_wick_ratio
            ):
                state = RegimeState.BEARISH
            else:
                state = RegimeState.NEUTRAL

        self._snapshot = RegimeSnapshot(
            state=state,
            timestamp=bar.timestamp,
            ha_body_ratio=round(body_ratio, 6),
            ha_upper_wick_ratio=round(upper_wick_ratio, 6),
            ha_lower_wick_ratio=round(lower_wick_ratio, 6),
            htf_bars_seen=self._htf_bars_seen,
            warmed_up=self._htf_bars_seen >= self._warmup_bars,
        )

        if self._logger is not None and state != prev_state:
            self._logger.log(
                "regime_transition",
                {
                    "symbol": bar.symbol,
                    "source": "HTF_HA",
                    "from_state": prev_state.value,
                    "to_state": state.value,
                    "ha_body_ratio": self._snapshot.ha_body_ratio,
                    "ha_upper_wick_ratio": self._snapshot.ha_upper_wick_ratio,
                    "ha_lower_wick_ratio": self._snapshot.ha_lower_wick_ratio,
                    "htf_bars_seen": self._htf_bars_seen,
                },
                timestamp=bar.timestamp,
            )

        return self._snapshot

    def current_snapshot(self) -> RegimeSnapshot:
        """Return latest sanitized HTF Heikin-Ashi regime snapshot."""
        return self._snapshot

    def reset(self) -> None:
        """Reset all encapsulated HA state."""
        self._prev_ha_open = None
        self._prev_ha_close = None
        self._htf_bars_seen = 0
        self._consec_bull = 0
        self._consec_bear = 0
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)


class CompositeRegimeFilter:
    """Combines HTF Heikin-Ashi and EMA regime filters; requires directional agreement."""

    def __init__(
        self,
        ha_filter: RegimeFilterProtocol,
        ema_filter: RegimeFilterProtocol,
        logger: EventLoggerProtocol | None = None,
    ) -> None:
        self._ha = ha_filter
        self._ema = ema_filter
        self._logger = logger
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)

    def _combine(self, ts: datetime) -> RegimeSnapshot:
        prev_state = self._snapshot.state
        ha_snap = self._ha.current_snapshot()
        ema_snap = self._ema.current_snapshot()

        if ha_snap.state == RegimeState.BULLISH and ema_snap.state == RegimeState.BULLISH:
            state = RegimeState.BULLISH
        elif ha_snap.state == RegimeState.BEARISH and ema_snap.state == RegimeState.BEARISH:
            state = RegimeState.BEARISH
        else:
            state = RegimeState.NEUTRAL

        self._snapshot = RegimeSnapshot(
            state=state,
            timestamp=ts,
            ha_body_ratio=ha_snap.ha_body_ratio,
            ha_upper_wick_ratio=ha_snap.ha_upper_wick_ratio,
            ha_lower_wick_ratio=ha_snap.ha_lower_wick_ratio,
            ema_value=ema_snap.ema_value,
            htf_bars_seen=ha_snap.htf_bars_seen,
            warmed_up=ha_snap.warmed_up and ema_snap.warmed_up,
        )
        if self._logger is not None and state != prev_state:
            self._logger.log(
                "regime_transition",
                {
                    "source": "HTF_HA_EMA",
                    "from_state": prev_state.value,
                    "to_state": state.value,
                    "ha_state": ha_snap.state.value,
                    "ema_state": ema_snap.state.value,
                },
                timestamp=ts,
            )
        return self._snapshot

    def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Propagate LTF bar to sub-filters and combine."""
        self._ha.on_ltf_bar(bar)
        self._ema.on_ltf_bar(bar)
        return self._combine(bar.timestamp)

    def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
        """Propagate closed HTF bar to sub-filters and combine."""
        self._ha.on_htf_bar(bar)
        self._ema.on_htf_bar(bar)
        return self._combine(bar.timestamp)

    def current_snapshot(self) -> RegimeSnapshot:
        """Return combined regime snapshot."""
        return self._snapshot

    def reset(self) -> None:
        """Reset both underlying filters."""
        self._ha.reset()
        self._ema.reset()
        self._snapshot = RegimeSnapshot(state=RegimeState.NEUTRAL, warmed_up=False)


def create_regime_filter(
    config: RegimeConfig,
    logger: EventLoggerProtocol | None = None,
) -> RegimeFilterProtocol:
    """Factory creating the concrete RegimeFilterProtocol for a RegimeConfig."""
    if config.mode == RegimeMode.NONE:
        return NullRegimeFilter()
    if config.mode == RegimeMode.EMA:
        return EmaRegimeFilter(
            period=config.ema_filter_period,
            timeframe=config.ema_timeframe,
            logger=logger,
        )
    if config.mode == RegimeMode.HTF_HA:
        return HeikinAshiRegimeFilter(
            warmup_bars=config.ha_warmup_bars,
            confirm_bars=config.ha_confirm_bars,
            min_body_ratio=config.ha_min_body_ratio,
            max_opposing_wick_ratio=config.ha_max_opposing_wick_ratio,
            logger=logger,
        )
    if config.mode == RegimeMode.HTF_HA_EMA:
        ha = HeikinAshiRegimeFilter(
            warmup_bars=config.ha_warmup_bars,
            confirm_bars=config.ha_confirm_bars,
            min_body_ratio=config.ha_min_body_ratio,
            max_opposing_wick_ratio=config.ha_max_opposing_wick_ratio,
        )
        ema = EmaRegimeFilter(
            period=config.ema_filter_period,
            timeframe=config.ema_timeframe,
        )
        return CompositeRegimeFilter(ha_filter=ha, ema_filter=ema, logger=logger)
    raise ValueError(f"Unsupported RegimeMode: {config.mode}")
