"""Market data feeds: real-time Schwab WebSockets (LEVELONE_FUTURES & CHART_FUTURES) and historical replay."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import BrokerConfig, ContractConfig, StrategyConfig
from protocols import (
    Bar,
    ClockProtocol,
    EventLoggerProtocol,
    MarketEvent,
    QuoteTick,
    TradeTick,
)

# Schwab Streamer numeric field sets (aligned with schwabdev.translate.stream_fields)
# LEVELONE_FUTURES: 0=Symbol, 1=Bid, 2=Ask, 3=Last, 4=BidSize, 5=AskSize,
#                   8=TotalVol, 9=LastSize, 10=QuoteTime(ms), 11=TradeTime(ms), 24=Mark, 34=ActiveSymbol
LEVELONE_FUTURES_FIELDS = "0,1,2,3,4,5,8,9,10,11,24,34"

# CHART_FUTURES: 0=key, 1=ChartTime(ms), 2=Open, 3=High, 4=Low, 5=Close, 6=Volume
CHART_FUTURES_FIELDS = "0,1,2,3,4,5,6"


def _is_cme_market_closed(ts: datetime, tz_name: str = "America/New_York") -> bool:
    """Return True during CME equity index maintenance (17:00-18:00 ET) or weekend closure."""
    aware = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    local = aware.astimezone(ZoneInfo(tz_name))
    wd = local.weekday()  # Mon=0 .. Sun=6
    hm = (local.hour, local.minute)
    if wd == 5:  # Saturday all day
        return True
    if wd == 4 and hm >= (17, 0):  # Friday >= 17:00 ET
        return True
    if wd == 6 and hm < (18, 0):  # Sunday < 18:00 ET
        return True
    return (17, 0) <= hm < (18, 0)  # Daily CME halt 17:00-18:00 ET


def _epoch_ms_to_utc(raw: Any, fallback: datetime) -> datetime:
    """Convert Schwab epoch milliseconds (or seconds) to timezone-aware UTC datetime."""
    if raw is None:
        return fallback
    try:
        val = float(raw)
        if val <= 0:
            return fallback
        if val > 1e11:
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return fallback


class TickBarBuilder:
    """Aggregates real-time WebSocket TradeTicks into clock-aligned raw LTF bars."""

    def __init__(
        self,
        ltf_minutes: int,
        symbol: str,
        tz_name: str = "America/New_York",
    ) -> None:
        self._ltf_minutes = ltf_minutes
        self._ltf_delta = timedelta(minutes=ltf_minutes)
        self._symbol = symbol
        self._tz = ZoneInfo(tz_name)

        self._bucket_close: datetime | None = None
        self._open: Decimal | None = None
        self._high: Decimal | None = None
        self._low: Decimal | None = None
        self._close: Decimal | None = None
        self._volume: int = 0

    def _compute_bucket_close(self, tick_ts: datetime) -> datetime:
        aware = tick_ts if tick_ts.tzinfo is not None else tick_ts.replace(tzinfo=timezone.utc)
        local_dt = aware.astimezone(self._tz)
        minutes_since_midnight = local_dt.hour * 60 + local_dt.minute
        bucket_start_min = (minutes_since_midnight // self._ltf_minutes) * self._ltf_minutes
        day_start = local_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        bucket_open = day_start + timedelta(minutes=bucket_start_min)
        bucket_close = bucket_open + self._ltf_delta
        return bucket_close.astimezone(aware.tzinfo)

    def update(self, tick: TradeTick) -> Bar | None:
        """Ingest one real-time trade tick and emit a closed LTF Bar when bucket rolls."""
        target_close = self._compute_bucket_close(tick.timestamp)
        emitted: Bar | None = None

        if self._bucket_close is not None and target_close > self._bucket_close:
            assert (
                self._open is not None
                and self._high is not None
                and self._low is not None
                and self._close is not None
            )
            emitted = Bar(
                timestamp=self._bucket_close,
                open=self._open,
                high=self._high,
                low=self._low,
                close=self._close,
                volume=self._volume,
                symbol=self._symbol,
            )
            self._bucket_close = None

        if self._bucket_close is None:
            self._bucket_close = target_close
            self._open = tick.price
            self._high = tick.price
            self._low = tick.price
            self._close = tick.price
            self._volume = tick.size
        else:
            assert self._high is not None and self._low is not None
            self._high = max(self._high, tick.price)
            self._low = min(self._low, tick.price)
            self._close = tick.price
            self._volume += tick.size

        return emitted


class _ChartLtfAggregator:
    """Rolls closed 1-minute CHART_FUTURES bars into clock-aligned LTF bars with zero lookahead."""

    def __init__(self, ltf_minutes: int, tz_name: str = "America/New_York") -> None:
        self._ltf_minutes = ltf_minutes
        self._ltf_delta = timedelta(minutes=ltf_minutes)
        self._one_min = timedelta(minutes=1)
        self._tz = ZoneInfo(tz_name)

        self._bucket_close: datetime | None = None
        self._open: Decimal | None = None
        self._high: Decimal | None = None
        self._low: Decimal | None = None
        self._close: Decimal | None = None
        self._volume: int = 0
        self._symbol: str = ""

    def _compute_bucket_close(self, bar_close_ts: datetime) -> datetime:
        aware = (
            bar_close_ts
            if bar_close_ts.tzinfo is not None
            else bar_close_ts.replace(tzinfo=timezone.utc)
        )
        local_open = (aware - self._one_min).astimezone(self._tz)
        minutes_since_midnight = local_open.hour * 60 + local_open.minute
        bucket_start_min = (minutes_since_midnight // self._ltf_minutes) * self._ltf_minutes
        day_start = local_open.replace(hour=0, minute=0, second=0, microsecond=0)
        bucket_open = day_start + timedelta(minutes=bucket_start_min)
        bucket_close = bucket_open + self._ltf_delta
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
        self._bucket_close = None
        self._open = None
        self._high = None
        self._low = None
        self._close = None
        self._volume = 0
        self._symbol = ""
        return bar

    def update(self, bar_1m: Bar) -> list[Bar]:
        """Consume a closed 1-minute bar and return any completed LTF bars (0, 1, or 2 on gap+close)."""
        if self._ltf_minutes <= 1:
            return [bar_1m]

        target_close = self._compute_bucket_close(bar_1m.timestamp)
        emitted: list[Bar] = []

        if self._bucket_close is not None and target_close > self._bucket_close:
            emitted.append(self._flush_current())

        if self._bucket_close is None:
            self._bucket_close = target_close
            self._open = bar_1m.open
            self._high = bar_1m.high
            self._low = bar_1m.low
            self._close = bar_1m.close
            self._volume = bar_1m.volume
            self._symbol = bar_1m.symbol
        else:
            assert self._high is not None and self._low is not None
            self._high = max(self._high, bar_1m.high)
            self._low = min(self._low, bar_1m.low)
            self._close = bar_1m.close
            self._volume += bar_1m.volume

        if bar_1m.timestamp >= self._bucket_close:
            emitted.append(self._flush_current())

        return emitted


class SchwabMarketDataFeed:
    """Real-time Schwab WebSocket futures feed (`LEVELONE_FUTURES` & `CHART_FUTURES`).

    Uses `schwabdev.Stream` (`wss://streamer-api.schwab.com/ws`) for sub-second L1
    bid/ask/trade streaming and 1-minute futures OHLCV candles rolled up to
    ``strategy.ltf_minutes``. Zero REST price polling and strictly zero mock/synthetic
    data fallbacks.
    """

    def __init__(
        self,
        schwab_client: Any,
        contract_config: ContractConfig,
        strategy_config: StrategyConfig,
        broker_config: BrokerConfig,
        clock: ClockProtocol,
        logger: EventLoggerProtocol | None = None,
        tz_name: str = "America/New_York",
        schwab_stream: Any | None = None,
    ) -> None:
        self._client = schwab_client
        self._contract = contract_config
        self._strategy = strategy_config
        self._broker_cfg = broker_config
        self._clock = clock
        self._logger = logger
        self._tz_name = tz_name

        self._resolved_symbol: str = contract_config.resolve_contract_symbol(clock.now())
        self._subscribed_symbols: list[str] = self._build_subscription_list()
        self._queue: asyncio.Queue[MarketEvent] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._injected_stream: Any | None = schwab_stream
        self._stream: Any | None = schwab_stream
        self._connected: bool = False
        self._stop_requested: bool = False
        self._last_event_ts: datetime | None = None

        # Incremental L1 BBO state per symbol (Schwab sends partial delta fields)
        self._l1_state: dict[str, dict[str, Any]] = {}
        # Latest in-progress CHART_FUTURES candle per symbol (emitted strictly on close)
        self._pending_chart_bars: dict[str, tuple[int, Bar]] = {}
        self._last_emitted_chart_ms: dict[str, int] = {}
        self._chart_ltf_aggregators: dict[str, _ChartLtfAggregator] = {}
        self._chart_bars_seen: set[str] = set()
        self._tick_bar_builders: dict[str, TickBarBuilder] = {}

    def _build_subscription_list(self) -> list[str]:
        now = self._clock.now()
        if not self._broker_cfg.stream_all_symbols:
            return [self._resolved_symbol]
        syms: list[str] = []
        for root in self._contract.symbol:
            code = self._contract.resolve_contract_symbol(now, symbol=root)
            if code not in syms:
                syms.append(code)
        if self._resolved_symbol not in syms:
            syms.insert(0, self._resolved_symbol)
        return syms

    @property
    def resolved_symbol(self) -> str:
        """Active Schwab futures contract symbol (e.g., '/MESH27')."""
        return self._resolved_symbol

    @property
    def subscribed_symbols(self) -> list[str]:
        """All Schwab futures symbols subscribed on LEVELONE_FUTURES."""
        return list(self._subscribed_symbols)

    @property
    def last_event_timestamp(self) -> datetime | None:
        """Timestamp of the most recent live Schwab WebSocket event."""
        return self._last_event_ts

    def is_stale(self, now: datetime | None = None) -> bool:
        """Return True if no live quote/trade arrived within max_quote_staleness_sec."""
        if self._last_event_ts is None:
            return True
        current = now or self._clock.now()
        return (current - self._last_event_ts).total_seconds() > self._broker_cfg.max_quote_staleness_sec

    def _enqueue(self, event: MarketEvent) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
        else:
            self._queue.put_nowait(event)

    def parse_message(self, raw_message: str | dict[str, Any]) -> list[MarketEvent]:
        """Parse a raw Schwab Streamer JSON frame into typed QuoteTick, TradeTick, and Bar events."""
        if isinstance(raw_message, str):
            try:
                payload = json.loads(raw_message)
            except json.JSONDecodeError:
                return []
        else:
            payload = raw_message

        if not isinstance(payload, dict):
            return []

        events: list[MarketEvent] = []
        now_fallback = self._clock.now()

        # Log any Schwab Streamer subscription errors (response.content.code != 0)
        for resp in payload.get("response", []):
            if isinstance(resp, dict):
                content = resp.get("content") or {}
                code = content.get("code", 0)
                if code not in (0, "0", None) and self._logger is not None:
                    self._logger.log(
                        "schwab_stream_response_error",
                        {
                            "service": resp.get("service"),
                            "command": resp.get("command"),
                            "code": code,
                            "msg": content.get("msg"),
                        },
                        timestamp=now_fallback,
                    )

        for section in payload.get("data", []):
            if not isinstance(section, dict):
                continue
            service = str(section.get("service", "")).upper()
            section_ts = _epoch_ms_to_utc(section.get("timestamp"), now_fallback)

            if service == "LEVELONE_FUTURES":
                for item in section.get("content", []):
                    if not isinstance(item, dict):
                        continue
                    sym = str(item.get("key") or item.get("0") or self._resolved_symbol).upper()
                    state = self._l1_state.setdefault(sym, {})
                    quote_updated = False

                    if "1" in item and item["1"] is not None:
                        state["bid"] = Decimal(str(item["1"]))
                        quote_updated = True
                    if "2" in item and item["2"] is not None:
                        state["ask"] = Decimal(str(item["2"]))
                        quote_updated = True
                    if "4" in item and item["4"] is not None:
                        state["bid_size"] = int(item["4"])
                    if "5" in item and item["5"] is not None:
                        state["ask_size"] = int(item["5"])

                    quote_ts = _epoch_ms_to_utc(item.get("10"), section_ts)
                    if (
                        quote_updated
                        and state.get("bid") is not None
                        and state.get("ask") is not None
                        and state["bid"] > Decimal("0")
                        and state["ask"] > Decimal("0")
                    ):
                        self._last_event_ts = quote_ts
                        events.append(
                            QuoteTick(
                                timestamp=quote_ts,
                                bid=state["bid"],
                                ask=state["ask"],
                                bid_size=int(state.get("bid_size", 0)),
                                ask_size=int(state.get("ask_size", 0)),
                                symbol=sym,
                            )
                        )

                    if "3" in item and item["3"] is not None:
                        last_px = Decimal(str(item["3"]))
                        if last_px > Decimal("0"):
                            trade_ts = _epoch_ms_to_utc(item.get("11"), section_ts)
                            self._last_event_ts = trade_ts
                            trade = TradeTick(
                                timestamp=trade_ts,
                                price=last_px,
                                size=max(1, int(item.get("9") or 1)),
                                symbol=sym,
                            )
                            events.append(trade)
                            # Fallback tick-to-bar aggregation per symbol if CHART_FUTURES is not arriving
                            if sym not in self._chart_bars_seen:
                                builder = self._tick_bar_builders.get(sym)
                                if builder is None:
                                    builder = TickBarBuilder(
                                        ltf_minutes=self._strategy.ltf_minutes,
                                        symbol=sym,
                                        tz_name=self._tz_name,
                                    )
                                    self._tick_bar_builders[sym] = builder
                                closed_bar = builder.update(trade)
                                if closed_bar is not None:
                                    events.append(closed_bar)

            elif service == "CHART_FUTURES":
                for item in section.get("content", []):
                    if not isinstance(item, dict):
                        continue
                    sym = str(item.get("key") or item.get("0") or self._resolved_symbol).upper()
                    chart_ms = item.get("1")
                    if chart_ms is None:
                        continue
                    try:
                        chart_ms_int = int(chart_ms)
                        o = Decimal(str(item["2"]))
                        h = Decimal(str(item["3"]))
                        low_px = Decimal(str(item["4"]))
                        c = Decimal(str(item["5"]))
                        v = int(float(item.get("6") or 0))
                    except (KeyError, ValueError, TypeError):
                        continue

                    bar_open_ts = _epoch_ms_to_utc(chart_ms_int, section_ts)
                    bar_close_ts = bar_open_ts + timedelta(minutes=1)
                    bar = Bar(
                        timestamp=bar_close_ts,
                        open=o,
                        high=h,
                        low=low_px,
                        close=c,
                        volume=v,
                        symbol=sym,
                    )
                    self._chart_bars_seen.add(sym)
                    self._last_event_ts = section_ts

                    last_emitted = self._last_emitted_chart_ms.get(sym)
                    if last_emitted is not None and chart_ms_int <= last_emitted:
                        continue

                    prev = self._pending_chart_bars.get(sym)
                    if prev is not None and chart_ms_int > prev[0]:
                        # Previous buffered minute bar is now definitively closed (zero lookahead)
                        self._pending_chart_bars.pop(sym, None)
                        self._last_emitted_chart_ms[sym] = prev[0]
                        events.extend(self._emit_closed_chart_bar(sym, prev[1]))

                    if section_ts >= bar_close_ts:
                        # Schwab CHART_FUTURES delivered an already-closed 1m candle:
                        # emit immediately instead of waiting 60s for the next minute's candle.
                        self._pending_chart_bars.pop(sym, None)
                        self._last_emitted_chart_ms[sym] = chart_ms_int
                        events.extend(self._emit_closed_chart_bar(sym, bar))
                    else:
                        # In-progress intra-minute candle: buffer until closed (zero lookahead).
                        self._pending_chart_bars[sym] = (chart_ms_int, bar)

        return events

    def _emit_closed_chart_bar(self, sym: str, bar_1m: Bar) -> list[Bar]:
        """Roll a closed 1m CHART_FUTURES candle up to strategy.ltf_minutes."""
        if self._strategy.ltf_minutes <= 1:
            return [bar_1m]
        agg = self._chart_ltf_aggregators.get(sym)
        if agg is None:
            agg = _ChartLtfAggregator(
                ltf_minutes=self._strategy.ltf_minutes,
                tz_name=self._tz_name,
            )
            self._chart_ltf_aggregators[sym] = agg
        return agg.update(bar_1m)

    def _on_schwab_message(self, message: str) -> None:
        for ev in self.parse_message(message):
            self._enqueue(ev)

    async def _start_and_subscribe(self, force_new_stream: bool = False) -> None:
        """Start (or restart) schwabdev.Stream, wait for LOGIN handshake, and send SUBS."""
        self._resolved_symbol = self._contract.resolve_contract_symbol(self._clock.now())
        self._subscribed_symbols = self._build_subscription_list()

        if force_new_stream and self._injected_stream is None:
            stream = None
        else:
            stream = self._stream or getattr(self._client, "stream", None)

        if stream is None:
            import schwabdev

            stream = schwabdev.Stream(self._client)

        self._stream = stream
        stream.start(receiver=self._on_schwab_message)
        # Wait briefly for schwabdev Stream LOGIN handshake (stream.active == True) to avoid startup race
        if hasattr(stream, "active"):
            deadline = asyncio.get_running_loop().time() + 5.0
            while not getattr(stream, "active", False) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.05)

        # Send WebSocket subscriptions for all configured SPX/QQQ cash-settled futures
        stream.send(
            stream.level_one_futures(
                self._subscribed_symbols,
                LEVELONE_FUTURES_FIELDS,
                command="SUBS",
            )
        )
        stream.send(
            stream.chart_futures(
                self._subscribed_symbols,
                CHART_FUTURES_FIELDS,
                command="SUBS",
            )
        )

    async def connect(self) -> None:
        """Start Schwab Streamer WebSocket and subscribe to LEVELONE_FUTURES + CHART_FUTURES."""
        if self._connected:
            return

        self._loop = asyncio.get_running_loop()
        self._stop_requested = False
        await self._start_and_subscribe(force_new_stream=False)
        self._connected = True
        if self._logger is not None:
            self._logger.log(
                "feed_connected",
                {
                    "provider": "schwab",
                    "root_symbol": self._contract.active_root,
                    "symbol": self._resolved_symbol,
                    "subscribed_symbols": self._subscribed_symbols,
                },
                timestamp=self._clock.now(),
            )

    async def _reconnect(self, attempt: int) -> bool:
        """Tear down stale/dead Schwab WebSocket, refresh session, and re-subscribe."""
        old_stream = self._stream
        self._stream = self._injected_stream
        if old_stream is not None and hasattr(old_stream, "stop"):
            try:
                if self._injected_stream is None:
                    await asyncio.to_thread(old_stream.stop)
                else:
                    old_stream.stop()
            except Exception:
                pass

        try:
            # Refresh OAuth access token if schwabdev exposes tokens.update_tokens()
            tokens = getattr(self._client, "tokens", None)
            if tokens is not None and hasattr(tokens, "update_tokens"):
                try:
                    await asyncio.to_thread(tokens.update_tokens)
                except Exception:
                    pass

            await self._start_and_subscribe(force_new_stream=True)
            self._connected = True
            if self._logger is not None:
                self._logger.log(
                    "feed_reconnected",
                    {
                        "provider": "schwab",
                        "attempt": attempt,
                        "subscribed_symbols": self._subscribed_symbols,
                    },
                    timestamp=self._clock.now(),
                )
            return True
        except Exception as exc:
            if self._logger is not None:
                self._logger.log(
                    "feed_reconnect_error",
                    {
                        "provider": "schwab",
                        "attempt": attempt,
                        "error": str(exc),
                    },
                    timestamp=self._clock.now(),
                )
            return False

    async def disconnect(self) -> None:
        """Stop Schwab WebSocket stream cleanly."""
        self._stop_requested = True
        if not self._connected:
            return
        try:
            if self._stream is not None and hasattr(self._stream, "stop"):
                if self._injected_stream is None:
                    await asyncio.to_thread(self._stream.stop)
                else:
                    self._stream.stop()
        finally:
            self._connected = False
            self._stream = None

    async def fetch_bars_for_symbol(self, symbol: str, count: int) -> list[Bar]:
        """One-time startup bootstrap of historical 1m bars for any Schwab futures symbol."""
        if count <= 0 or not hasattr(self._client, "price_history"):
            return []
        try:
            resp = await asyncio.to_thread(
                self._client.price_history,
                symbol,
                periodType="day",
                period=2,
                frequencyType="minute",
                frequency=self._strategy.ltf_minutes,
                needExtendedHoursData=True,
            )
            if not getattr(resp, "ok", False):
                return []
            candles = resp.json().get("candles", [])
            now = self._clock.now()
            ltf_delta = timedelta(minutes=self._strategy.ltf_minutes)
            bars: list[Bar] = []
            for item in candles[-count:]:
                open_ts = _epoch_ms_to_utc(item.get("datetime"), now)
                close_ts = open_ts + ltf_delta
                if close_ts > now:
                    continue
                bars.append(
                    Bar(
                        timestamp=close_ts,
                        open=Decimal(str(item["open"])),
                        high=Decimal(str(item["high"])),
                        low=Decimal(str(item["low"])),
                        close=Decimal(str(item["close"])),
                        volume=int(item.get("volume", 0)),
                        symbol=symbol,
                    )
                )
            return bars
        except Exception as exc:
            if self._logger is not None:
                self._logger.log(
                    "warmup_history_skipped",
                    {"symbol": symbol, "error": str(exc)},
                    timestamp=self._clock.now(),
                )
            return []

    async def fetch_warmup_bars(self, count: int) -> list[Bar]:
        """One-time startup bootstrap of historical LTF bars for ALL subscribed symbols."""
        if len(self._subscribed_symbols) <= 1:
            return await self.fetch_bars_for_symbol(self._resolved_symbol, count)
        by_sym = await self.fetch_radar_warmup_bars(count)
        merged: list[Bar] = []
        for sym_bars in by_sym.values():
            merged.extend(sym_bars)
        merged.sort(key=lambda b: b.timestamp)
        return merged

    async def fetch_radar_warmup_bars(self, count: int = 200) -> dict[str, list[Bar]]:
        """Backfill recent historical bars for all subscribed SPX/QQQ Radar symbols on startup."""
        results: dict[str, list[Bar]] = {}
        for sym in self._subscribed_symbols:
            results[sym] = await self.fetch_bars_for_symbol(sym, count)
        return results

    async def stream(self) -> AsyncIterator[MarketEvent]:
        """Yield real-time QuoteTick, TradeTick, and closed Bar events with auto-reconnect."""
        if not self._connected:
            raise RuntimeError("SchwabMarketDataFeed must be connected before streaming")

        consecutive_timeouts = 0
        reconnect_attempt = 0

        while not self._stop_requested:
            try:
                event = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=self._broker_cfg.max_quote_staleness_sec,
                )
                consecutive_timeouts = 0
                reconnect_attempt = 0
                yield event
            except TimeoutError:
                if self._stop_requested:
                    break
                consecutive_timeouts += 1
                now = self._clock.now()
                market_closed = _is_cme_market_closed(now, self._tz_name)

                # Throttle stale warnings: log once per stall episode instead of spamming every 5s
                if consecutive_timeouts == 1 and self._logger is not None:
                    self._logger.log(
                        "feed_stale_warning",
                        {
                            "symbol": self._resolved_symbol,
                            "subscribed_symbols": self._subscribed_symbols,
                            "max_staleness_sec": self._broker_cfg.max_quote_staleness_sec,
                            "market_closed": market_closed,
                        },
                        timestamp=now,
                    )

                if market_closed:
                    continue

                stream_dead = self._stream is None or (
                    hasattr(self._stream, "active") and not getattr(self._stream, "active")
                )
                if stream_dead or consecutive_timeouts >= 3:
                    reconnect_attempt += 1
                    backoff = min(
                        60.0,
                        self._broker_cfg.reconnect_backoff_sec * (2 ** min(reconnect_attempt - 1, 5)),
                    )
                    if reconnect_attempt > 1:
                        await asyncio.sleep(backoff)
                    if self._stop_requested:
                        break
                    ok = await self._reconnect(attempt=reconnect_attempt)
                    if ok:
                        consecutive_timeouts = 0


class HistoricalFileDataFeed:
    """Offline CSV/Parquet historical OHLCV bar replay feed (strictly for backtests)."""

    def __init__(
        self,
        file_path: Path | str,
        symbol: str = "MES",
        timestamp_col: str = "timestamp",
    ) -> None:
        self._path = Path(file_path)
        self._symbol = symbol
        self._timestamp_col = timestamp_col
        self._bars: list[Bar] = []

    def load_bars(self) -> list[Bar]:
        """Load and validate chronological raw OHLCV bars from CSV or Parquet."""
        if not self._path.exists():
            raise FileNotFoundError(f"Historical data file not found: {self._path}")

        suffix = self._path.suffix.lower()
        if suffix == ".parquet":
            df = pd.read_parquet(self._path)
        elif suffix == ".csv":
            df = pd.read_csv(self._path)
        else:
            raise ValueError(f"Unsupported historical file format: {suffix}")

        cols = {c.lower(): c for c in df.columns}
        ts_col = cols.get(self._timestamp_col.lower()) or cols.get("datetime") or cols.get("time")
        if ts_col is None:
            raise ValueError(f"Timestamp column not found in {list(df.columns)}")

        timestamps = pd.to_datetime(df[ts_col], utc=True)
        df = df.assign(parsed_ts=timestamps).sort_values("parsed_ts", kind="mergesort")

        vol_series = df[cols["volume"]].tolist() if "volume" in cols else [0] * len(df)
        bars: list[Bar] = [
            Bar(
                timestamp=ts.to_pydatetime(),
                open=Decimal(str(open_px)),
                high=Decimal(str(high_px)),
                low=Decimal(str(low_px)),
                close=Decimal(str(close_px)),
                volume=int(vol),
                symbol=self._symbol,
            )
            for ts, open_px, high_px, low_px, close_px, vol in zip(
                df["parsed_ts"],
                df[cols["open"]],
                df[cols["high"]],
                df[cols["low"]],
                df[cols["close"]],
                vol_series,
                strict=True,
            )
        ]
        self._bars = bars
        return list(bars)

    async def connect(self) -> None:
        """Load historical file into memory."""
        self.load_bars()

    async def disconnect(self) -> None:
        """Release cached bars."""
        self._bars = []

    async def fetch_warmup_bars(self, count: int) -> list[Bar]:
        """Return leading slice of historical bars if requested."""
        if not self._bars:
            self.load_bars()
        return self._bars[:count]

    async def stream(self) -> AsyncIterator[MarketEvent]:
        """Stream historical raw LTF bars in strict chronological order."""
        if not self._bars:
            self.load_bars()
        for bar in self._bars:
            yield bar
