"""Thread-safe DI controller bridging the Flask dashboard with the futures trading engine."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import threading
import time
import tomllib
from collections import deque
from dataclasses import asdict
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from backtester import BacktestMetrics, run_regime_ab_comparison
from config import AppSettings, ExecutionMode, load_settings
from container import build_backtester, build_runtime_app, validate_runtime_safety
from infrastructure import SystemClock, compute_trading_date_et
from market_data import HistoricalFileDataFeed
from protocols import (
    Bar,
    ClockProtocol,
    ExitReason,
    MarketEvent,
    QuoteTick,
    RegimeState,
    TradeTick,
)

ET_ZONE = ZoneInfo("America/New_York")

SPX_QQQ_LABELS: dict[str, str] = {
    "MES": "Micro E-mini S&P 500 (SPX)",
    "ES": "E-mini S&P 500 (SPX)",
    "MNQ": "Micro E-mini Nasdaq-100 (QQQ)",
    "NQ": "E-mini Nasdaq-100 (QQQ)",
}


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace() (Windows lock-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        last_err: PermissionError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
        if last_err is not None:
            path.write_text(content, encoding="utf-8")
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        formatted = f"{val:.6f}".rstrip("0")
        if formatted.endswith("."):
            formatted += "0"
        return formatted
    if isinstance(val, Decimal):
        return f'"{val}"'
    if isinstance(val, dt_time):
        return f'"{val.strftime("%H:%M")}"'
    if isinstance(val, (datetime, date)):
        return f'"{val.isoformat()}"'
    if isinstance(val, Enum):
        return f'"{val.value}"'
    if isinstance(val, (list, tuple)):
        inner = ", ".join(_format_toml_value(item) for item in val)
        return f"[{inner}]"
    if isinstance(val, Path):
        val = val.as_posix()
    text = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def serialize_toml_document(data: dict[str, Any]) -> str:
    """Serialize nested TOML sections into a clean, readable config.toml document."""
    lines: list[str] = [
        "# =============================================================================",
        "# Automated FVG + Doji Futures Bot (SPX & QQQ CME Cash-Settled) - Config",
        "# =============================================================================",
        "# Secrets (SCHWAB_APP_KEY, SCHWAB_APP_SECRET, SCHWAB_CALLBACK_URL,",
        "# SCHWAB_TOKEN_FILE, SCHWAB_ACCOUNT_ID) belong strictly in .env.",
        "",
    ]

    def _toml_key(key: str) -> str:
        if key and all(c.isascii() and (c.isalnum() or c in "_-") for c in key):
            return key
        escaped = key.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    def _emit_table(table_path: str, table_dict: dict[str, Any]) -> None:
        scalars: list[tuple[str, Any]] = []
        subtables: list[tuple[str, dict[str, Any]]] = []
        for k, v in table_dict.items():
            if isinstance(v, dict):
                subtables.append((k, v))
            elif v is not None:
                scalars.append((k, v))

        if scalars or not subtables:
            lines.append(f"[{table_path}]")
            for k, v in scalars:
                lines.append(f"{_toml_key(k)} = {_format_toml_value(v)}")
            lines.append("")

        for sub_k, sub_v in subtables:
            # Render [contract.symbol] entries compactly as inline tables for readability
            if table_path == "contract" and sub_k == "symbol":
                lines.append("[contract.symbol]")
                for sym_k, sym_spec in sub_v.items():
                    if isinstance(sym_spec, dict):
                        pairs = ", ".join(
                            f"{_toml_key(sk)} = {_format_toml_value(sv)}"
                            for sk, sv in sym_spec.items()
                            if sv is not None
                        )
                        lines.append(f"{_toml_key(sym_k)} = {{ {pairs} }}")
                    else:
                        lines.append(f"{_toml_key(sym_k)} = {_format_toml_value(sym_spec)}")
                lines.append("")
            else:
                _emit_table(f"{table_path}.{_toml_key(sub_k)}", sub_v)

    for section_key, section_val in data.items():
        if isinstance(section_val, dict):
            _emit_table(_toml_key(section_key), section_val)

    return "\n".join(lines).rstrip() + "\n"


def _deep_merge_dict(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def to_json_safe(val: Any) -> Any:
    """Recursively convert domain objects into JSON-serializable primitives."""
    if isinstance(val, dict):
        return {str(k): to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [to_json_safe(v) for v in val]
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, dt_time):
        return val.strftime("%H:%M")
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, Path):
        return val.as_posix()
    return val


def classify_cme_session(now_utc: datetime, settings: AppSettings) -> tuple[str, str]:
    """Return (session_phase_label, badge_variant) in America/New_York."""
    et_dt = now_utc.astimezone(ET_ZONE)
    weekday = et_dt.weekday()  # 0=Mon..6=Sun
    t = et_dt.time()

    if weekday == 5 or (weekday == 4 and t >= dt_time(17, 0)) or (weekday == 6 and t < dt_time(18, 0)):
        return "CME WEEKEND CLOSED", "red"
    if dt_time(17, 0) <= t < dt_time(18, 0):
        return "CME MAINTENANCE HALT (17:00-18:00 ET)", "red"
    if settings.risk.auto_flatten_et <= t < dt_time(17, 0):
        return "AUTO-FLATTEN WINDOW", "amber"
    if settings.risk.session_start_et <= t <= settings.risk.session_end_et:
        return "RTH ENTRY WINDOW OPEN", "green"
    if settings.risk.session_end_et < t < settings.risk.auto_flatten_et:
        return "RTH MANAGE ONLY (NO NEW ENTRIES)", "amber"
    return "GLOBEX / ETH SESSION", "blue"


class _DashboardEventTap:
    """EventLoggerProtocol decorator forwarding live events into controller ring buffers."""

    def __init__(self, inner: Any, controller: FuturesBotController) -> None:
        self._inner = inner
        self._controller = controller

    def log(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        self._inner.log(event_type, payload, timestamp=timestamp)
        self._controller.record_event(event_type, payload, timestamp=timestamp)

    def close(self) -> None:
        self._inner.close()


class FuturesBotController:
    """Thread-safe controller managing bot lifecycle, telemetry, config, logs, and counterfactuals."""

    def __init__(
        self,
        config_path: Path = Path("config.toml"),
        dotenv_path: Path = Path(".env"),
        clock: ClockProtocol | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.dotenv_path = Path(dotenv_path)
        self._clock: ClockProtocol = clock or SystemClock()

        self._lock = threading.RLock()
        self._running: bool = False
        self._confirm_live: bool = False
        self._started_at: datetime | None = None
        self._stopped_at: datetime | None = None
        self._started_monotonic: float | None = None
        self._last_error: str | None = None

        self._worker_thread: threading.Thread | None = None
        self._worker_loop: asyncio.AbstractEventLoop | None = None
        self._orchestrator: Any | None = None

        self._event_seq: int = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=250)
        self._live_bars: dict[str, deque[dict[str, Any]]] = {}
        self._live_quotes: dict[str, dict[str, Any]] = {}
        self._last_backtest_result: dict[str, Any] | None = None
        self._last_ab_results: list[dict[str, Any]] = []

        self._seed_events_from_today_jsonl()
        self.record_event(
            "dashboard_initialized",
            {"config_path": self.config_path.as_posix()},
            timestamp=self._clock.now(),
        )

    def load_current_settings(self) -> AppSettings:
        """Load validated AppSettings from config.toml and .env."""
        env_arg = self.dotenv_path if self.dotenv_path.exists() else None
        return load_settings(toml_path=self.config_path, env_file=env_arg)

    def read_raw_toml(self) -> str:
        """Return raw UTF-8 text of config.toml."""
        if not self.config_path.exists():
            return serialize_toml_document(to_json_safe(AppSettings().model_dump(exclude={"credentials"})))
        return self.config_path.read_text(encoding="utf-8")

    def save_raw_toml(self, raw_toml: str) -> AppSettings:
        """Validate raw TOML against AppSettings and atomically persist config.toml."""
        parsed = tomllib.loads(raw_toml)
        validated = AppSettings.model_validate(parsed)
        atomic_write_text(self.config_path, raw_toml.rstrip() + "\n")
        self.record_event(
            "config_saved",
            {
                "source": "raw_toml",
                "active_symbol": validated.contract.active_symbol,
                "regime_mode": validated.regime.mode.value,
                "execution_mode": validated.broker.execution_mode.value,
            },
            timestamp=self._clock.now(),
        )
        return validated

    def save_structured_config(self, updates: dict[str, Any]) -> tuple[str, AppSettings]:
        """Deep-merge structured form edits into config.toml, validate, and write atomically."""
        parsed_current = tomllib.loads(self.read_raw_toml())
        merged = _deep_merge_dict(parsed_current, updates)
        new_toml = serialize_toml_document(merged)
        re_parsed = tomllib.loads(new_toml)
        validated = AppSettings.model_validate(re_parsed)
        atomic_write_text(self.config_path, new_toml)
        self.record_event(
            "config_saved",
            {
                "source": "structured_editor",
                "active_symbol": validated.contract.active_symbol,
                "regime_mode": validated.regime.mode.value,
                "execution_mode": validated.broker.execution_mode.value,
            },
            timestamp=self._clock.now(),
        )
        return new_toml, validated

    def settings_to_structured_dict(self) -> dict[str, Any]:
        """Return JSON-safe structured config dictionary without exposing secrets."""
        settings = self.load_current_settings()
        return to_json_safe(settings.model_dump(exclude={"credentials"}))

    def record_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        """Append an event to the live SSE Decision Stream ring buffer."""
        ts = timestamp or self._clock.now()
        ts_et = ts.astimezone(ET_ZONE).strftime("%H:%M:%S ET")
        with self._lock:
            self._event_seq += 1
            self._events.append(
                {
                    "seq": self._event_seq,
                    "timestamp": ts.isoformat(),
                    "time_et": ts_et,
                    "event_type": event_type,
                    "payload": to_json_safe(payload),
                }
            )

    def _seed_events_from_today_jsonl(self) -> None:
        """Pre-populate recent decision stream events from today's ET-rolled JSONL log."""
        try:
            settings = self.load_current_settings()
            tdate = compute_trading_date_et(
                self._clock.now(),
                tz_name=settings.logging.timezone,
                rollover_time_et=settings.logging.rollover_time_et,
            )
            path = settings.logging.log_dir / f"{settings.logging.filename_prefix}_{tdate.isoformat()}.jsonl"
            if not path.is_file():
                return
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ts_str = rec.get("timestamp")
                ts = datetime.fromisoformat(ts_str) if ts_str else self._clock.now()
                ev_type = str(rec.get("event_type", "log"))
                payload = {
                    k: v for k, v in rec.items() if k not in ("timestamp", "trading_date_et", "event_type")
                }
                self.record_event(ev_type, payload, timestamp=ts)
        except Exception:
            pass

    def ingest_live_market_event(self, event: MarketEvent) -> None:
        """Capture real-time market events for radar and candlestick rendering (no mock data)."""
        with self._lock:
            if isinstance(event, QuoteTick):
                sym = event.symbol
                prev = self._live_quotes.get(sym, {})
                mid = float((event.bid + event.ask) / Decimal("2"))
                self._live_quotes[sym] = {
                    **prev,
                    "symbol": sym,
                    "bid": float(event.bid),
                    "ask": float(event.ask),
                    "bid_size": event.bid_size,
                    "ask_size": event.ask_size,
                    "mark": prev.get("last") or mid,
                    "timestamp": event.timestamp.isoformat(),
                }
            elif isinstance(event, TradeTick):
                sym = event.symbol
                prev = self._live_quotes.get(sym, {})
                self._live_quotes[sym] = {
                    **prev,
                    "symbol": sym,
                    "last": float(event.price),
                    "mark": float(event.price),
                    "timestamp": event.timestamp.isoformat(),
                }
            elif isinstance(event, Bar):
                sym = event.symbol
                buf = self._live_bars.setdefault(sym, deque(maxlen=500))
                epoch = int(event.timestamp.timestamp())
                row = {
                    "timestamp": event.timestamp.isoformat(),
                    "time_epoch": epoch,
                    "open": float(event.open),
                    "high": float(event.high),
                    "low": float(event.low),
                    "close": float(event.close),
                    "volume": event.volume,
                }
                if buf and buf[-1]["time_epoch"] == epoch:
                    buf[-1] = row
                elif not buf or epoch > buf[-1]["time_epoch"]:
                    buf.append(row)
                else:
                    # Insert/deduplicate chronologically when merging backfill with live bars
                    by_epoch = {b["time_epoch"]: b for b in buf}
                    by_epoch[epoch] = row
                    buf.clear()
                    for k in sorted(by_epoch)[-500:]:
                        buf.append(by_epoch[k])

                prev = self._live_quotes.get(sym, {})
                self._live_quotes[sym] = {
                    **prev,
                    "symbol": sym,
                    "mark": float(event.close),
                    "timestamp": event.timestamp.isoformat(),
                }

    def start(self, *, confirm_live: bool = False) -> dict[str, Any]:
        """Validate safety gates and start real-time Schwab TradingOrchestrator in background."""
        with self._lock:
            if self._running and self._worker_thread is not None and self._worker_thread.is_alive():
                return self.get_status()

            settings = self.load_current_settings()
            if settings.broker.execution_mode == ExecutionMode.LIVE and confirm_live:
                settings = settings.model_copy(
                    update={"broker": settings.broker.model_copy(update={"live_trading_confirmed": True})}
                )

            # Enforce strict real-time Schwab credentials & no-mock-data policy before spawning
            validate_runtime_safety(settings)

            from infrastructure import JsonlEventLogger

            inner_logger = JsonlEventLogger(config=settings.logging, clock=self._clock)
            tapped_logger = _DashboardEventTap(inner_logger, self)
            orchestrator = build_runtime_app(settings, event_logger=tapped_logger)

            # Wrap handle_event, warmup_with_bars, and feed.connect so all 4 Radar symbols backfill candles
            orig_handle = orchestrator.handle_event
            orig_warmup = orchestrator.warmup_with_bars
            orig_fetch_warmup = orchestrator._feed.fetch_warmup_bars

            def _tapped_handle(ev: MarketEvent) -> None:
                self.ingest_live_market_event(ev)
                orig_handle(ev)

            def _tapped_warmup(bars: list[Bar]) -> None:
                for b in bars:
                    self.ingest_live_market_event(b)
                orig_warmup(bars)

            async def _tapped_fetch_warmup(count: int) -> list[Bar]:
                return await orig_fetch_warmup(max(count, 200))

            orchestrator.handle_event = _tapped_handle  # type: ignore[method-assign]
            orchestrator.warmup_with_bars = _tapped_warmup  # type: ignore[method-assign]
            orchestrator._feed.fetch_warmup_bars = _tapped_fetch_warmup  # type: ignore[method-assign]

            self._orchestrator = orchestrator
            self._confirm_live = bool(confirm_live)
            self._running = True
            self._last_error = None
            self._started_at = self._clock.now()
            self._stopped_at = None
            self._started_monotonic = time.monotonic()

            self._worker_thread = threading.Thread(
                target=self._run_worker,
                args=(orchestrator,),
                name="fvg-doji-futures-worker",
                daemon=True,
            )
            self._worker_thread.start()
            self.record_event(
                "bot_started",
                {
                    "execution_mode": settings.broker.execution_mode.value,
                    "symbols": list(settings.contract.symbol.keys()),
                    "resolved_symbols": [
                        settings.contract.resolve_contract_symbol(self._clock.now(), symbol=r)
                        for r in settings.contract.symbol
                    ],
                    "regime_mode": settings.regime.mode.value,
                },
                timestamp=self._clock.now(),
            )
            return self.get_status()

    def _run_worker(self, orchestrator: Any) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._lock:
            self._worker_loop = loop
        try:
            loop.run_until_complete(orchestrator.run())
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            self.record_event("bot_error", {"error": str(exc)}, timestamp=self._clock.now())
        finally:
            try:
                loop.close()
            except Exception:
                pass
            with self._lock:
                self._running = False
                self._stopped_at = self._clock.now()
                self._started_monotonic = None
                self._worker_loop = None

    def stop(self) -> dict[str, Any]:
        """Gracefully stop the background orchestrator and flush state."""
        with self._lock:
            if not self._running:
                return self.get_status()
            loop = self._worker_loop
            worker = self._worker_thread
            orch = self._orchestrator

        if loop is not None and loop.is_running():
            def _cancel_all() -> None:
                for task in asyncio.all_tasks(loop):
                    task.cancel()

            loop.call_soon_threadsafe(_cancel_all)

        if worker is not None and worker.is_alive():
            worker.join(timeout=4.0)

        with self._lock:
            if orch is not None and hasattr(orch, "_counterfactuals"):
                try:
                    orch._counterfactuals.flush()
                except Exception:
                    pass
            self._running = False
            self._stopped_at = self._clock.now()
            self._started_monotonic = None
            self._worker_thread = None
            self.record_event("bot_stopped", {"reason": "operator_stop"}, timestamp=self._clock.now())
            return self.get_status()

    def panic_flatten_all(self) -> dict[str, Any]:
        """Immediately cancel working orders and flatten all open positions."""
        with self._lock:
            orch = self._orchestrator
            now = self._clock.now()
            if orch is None or not hasattr(orch, "_broker"):
                self.record_event(
                    "panic_flatten",
                    {"closed_count": 0, "status": "no_active_broker"},
                    timestamp=now,
                )
                return {"closed_count": 0, "fills": [], "message": "No active broker session."}
            fills = orch._broker.flatten_all(now, ExitReason.MANUAL)
            self.record_event(
                "panic_flatten",
                {"closed_count": len(fills), "reason": ExitReason.MANUAL.value},
                timestamp=now,
            )
            return {
                "closed_count": len(fills),
                "fills": [to_json_safe(asdict(f)) for f in fills],
                "message": f"Flattened {len(fills)} open position(s).",
            }

    def get_status(self) -> dict[str, Any]:
        """Return compact bot lifecycle and CME session status."""
        settings = self.load_current_settings()
        now = self._clock.now()
        phase, phase_badge = classify_cme_session(now, settings)
        with self._lock:
            uptime = (
                int(time.monotonic() - self._started_monotonic)
                if self._running and self._started_monotonic is not None
                else 0
            )
            resolved_sym = (
                self._orchestrator._feed.resolved_symbol
                if self._orchestrator is not None and hasattr(self._orchestrator._feed, "resolved_symbol")
                else settings.contract.resolve_contract_symbol(now)
            )
            tokens_db_path = settings.credentials.resolved_tokens_db(settings.broker.tokens_db)
            return {
                "running": self._running,
                "execution_mode": settings.broker.execution_mode.value,
                "confirm_live": self._confirm_live,
                "live_trading_confirmed": settings.broker.live_trading_confirmed,
                "has_schwab_credentials": settings.credentials.has_credentials(),
                "tokens_db_exists": tokens_db_path.is_file(),
                "tokens_db_path": tokens_db_path.as_posix(),
                "provider": settings.broker.provider,
                "stream_all_symbols": settings.broker.stream_all_symbols,
                "symbols": list(settings.contract.symbol.keys()),
                "active_root": settings.contract.active_root,
                "resolved_symbol": resolved_sym,
                "regime_mode": settings.regime.mode.value,
                "session_phase": phase,
                "session_badge": phase_badge,
                "clock_et": now.astimezone(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S %Z"),
                "clock_time_et": now.astimezone(ET_ZONE).strftime("%H:%M:%S ET"),
                "uptime_seconds": uptime,
                "started_at": self._started_at.isoformat() if self._started_at else None,
                "stopped_at": self._stopped_at.isoformat() if self._stopped_at else None,
                "last_error": self._last_error,
            }

    def _load_recent_jsonl_fills_and_daily_pnl(
        self,
        settings: AppSettings,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Scan ET-rolled logs/trades_YYYY-MM-DD.jsonl files for recent fills & calendar PnL."""
        fills: list[dict[str, Any]] = []
        daily_pnl: dict[str, dict[str, Any]] = {}
        log_dir = settings.logging.log_dir
        if not log_dir.is_dir():
            return fills, daily_pnl

        prefix = f"{settings.logging.filename_prefix}_"
        files = sorted(log_dir.glob(f"{prefix}*.jsonl"))
        for path in files[-60:]:
            date_part = path.stem.removeprefix(prefix)
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for raw in lines:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if rec.get("event_type") != "order_filled":
                    continue
                fills.append(rec)
                if rec.get("is_exit"):
                    tdate = str(rec.get("trading_date_et") or date_part)
                    pnl = float(rec.get("realized_pnl_usd") or 0.0)
                    bucket = daily_pnl.setdefault(
                        tdate,
                        {"date": tdate, "net_pnl": 0.0, "trades": 0, "wins": 0, "losses": 0},
                    )
                    bucket["net_pnl"] = round(bucket["net_pnl"] + pnl, 2)
                    bucket["trades"] += 1
                    if pnl > 0:
                        bucket["wins"] += 1
                    elif pnl < 0:
                        bucket["losses"] += 1

        fills.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
        return fills[:50], daily_pnl

    def _load_counterfactuals(self, settings: AppSettings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Read resolved counterfactual Parquet/CSV records from data/ for filter-alpha analysis."""
        out_dir = settings.counterfactual.output_dir
        records: list[dict[str, Any]] = []
        if out_dir.is_dir():
            candidates = sorted(
                list(out_dir.glob(f"{settings.counterfactual.filename_prefix}_*.parquet"))
                + list(out_dir.glob(f"{settings.counterfactual.filename_prefix}_*.csv"))
                + list(out_dir.glob("backtest_counterfactuals_*.parquet"))
                + list(out_dir.glob("backtest_counterfactuals_*.csv")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            frames: list[pd.DataFrame] = []
            for p in candidates[:10]:
                try:
                    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
                    if not df.empty:
                        frames.append(df)
                except Exception:
                    continue
            if frames:
                merged = pd.concat(frames, ignore_index=True)
                if {"signal_id", "fvg_id", "signal_timestamp"}.issubset(merged.columns):
                    merged = merged.drop_duplicates(
                        subset=["signal_id", "fvg_id", "signal_timestamp"],
                        keep="last",
                    )
                if "signal_timestamp" in merged.columns:
                    merged = merged.sort_values("signal_timestamp", ascending=False)
                records = merged.head(200).fillna("").to_dict(orient="records")

        # Compute filter-alpha breakdown by rejection_reason
        by_reason: dict[str, dict[str, Any]] = {}
        total_cf_pnl = 0.0
        total_cf_wins = 0
        for row in records:
            reason = str(row.get("rejection_reason", "UNKNOWN"))
            pnl = float(row.get("hypothetical_net_pnl_usd") or 0.0)
            total_cf_pnl += pnl
            if pnl > 0:
                total_cf_wins += 1
            grp = by_reason.setdefault(
                reason,
                {"reason": reason, "count": 0, "wins": 0, "net_pnl_usd": 0.0, "filter_value_added_usd": 0.0},
            )
            grp["count"] += 1
            if pnl > 0:
                grp["wins"] += 1
            grp["net_pnl_usd"] = round(grp["net_pnl_usd"] + pnl, 2)
            grp["filter_value_added_usd"] = round(-grp["net_pnl_usd"], 2)

        for grp in by_reason.values():
            grp["win_rate"] = round((grp["wins"] / grp["count"]) * 100.0, 1) if grp["count"] else 0.0

        summary = {
            "total_count": len(records),
            "win_rate_pct": round((total_cf_wins / len(records)) * 100.0, 1) if records else 0.0,
            "hypothetical_net_pnl_usd": round(total_cf_pnl, 2),
            "filter_value_added_usd": round(-total_cf_pnl, 2),
            "by_reason": sorted(by_reason.values(), key=lambda x: x["count"], reverse=True),
        }
        return records[:60], summary

    def list_historical_datasets(self) -> list[str]:
        """List available CSV/Parquet OHLCV bar datasets inside data/ for backtest runner."""
        settings = self.load_current_settings()
        data_dir = settings.counterfactual.output_dir
        if not data_dir.is_dir():
            return []
        datasets: list[str] = []
        for p in sorted(data_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".csv", ".parquet"):
                continue
            if p.name.startswith(("counterfactual_trades_", "backtest_counterfactuals_", "backtest_trades_")):
                continue
            datasets.append(p.as_posix())
        return datasets

    def get_candles(self, symbol: str, timeframe: str = "1M") -> dict[str, Any]:
        """Return raw OHLCV candles and active FVG overlays for a symbol (strictly real data)."""
        settings = self.load_current_settings()
        from config import extract_root_symbol

        root = extract_root_symbol(symbol, settings.contract.symbol.keys())
        resolved = settings.contract.resolve_contract_symbol(self._clock.now(), symbol=symbol)
        with self._lock:
            bars = list(
                self._live_bars.get(resolved)
                or self._live_bars.get(symbol)
                or self._live_bars.get(root)
                or []
            )
            fvgs: list[dict[str, Any]] = []
            regime_snap: dict[str, Any] = {"state": RegimeState.NEUTRAL.value}
            if self._orchestrator is not None:
                sym_fvgs = (
                    self._orchestrator.active_fvgs_for(symbol)
                    if hasattr(self._orchestrator, "active_fvgs_for")
                    else self._orchestrator._strategy.active_fvgs()
                )
                fvgs = [
                    {
                        "fvg_id": z.fvg_id,
                        "direction": z.direction.value,
                        "bottom": float(z.bottom),
                        "top": float(z.top),
                        "created_at": z.created_at.isoformat(),
                    }
                    for z in sym_fvgs
                ]
                snap = (
                    self._orchestrator.regime_snapshot_for(symbol)
                    if hasattr(self._orchestrator, "regime_snapshot_for")
                    else self._orchestrator._regime_filter.current_snapshot()
                )
                regime_snap = to_json_safe(asdict(snap))

        # Resample raw bars cleanly if user selects 5M/15M on chart
        tf_minutes = {"1M": 1, "5M": 5, "15M": 15}.get(timeframe.upper(), 1)
        if bars and tf_minutes > settings.strategy.ltf_minutes:
            df = pd.DataFrame(bars)
            df["dt"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("dt")
            agg = (
                df.resample(f"{tf_minutes}min", label="right", closed="right")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["open", "close"])
            )
            bars = [
                {
                    "timestamp": idx.isoformat(),
                    "time_epoch": int(idx.timestamp()),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": int(r["volume"]),
                }
                for idx, r in agg.iterrows()
            ]

        return {
            "symbol": symbol,
            "resolved_symbol": resolved,
            "timeframe": timeframe.upper(),
            "bars": bars[-200:],
            "active_fvgs": fvgs,
            "regime": regime_snap,
            "data_source": "schwab_websocket" if bars else "awaiting_live_schwab_stream",
        }

    def run_backtest_file(
        self,
        data_path: str,
        *,
        ab_sweep: bool = False,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Execute event-driven backtest or 4-way RegimeMode A/B sweep on a local file."""
        settings = self.load_current_settings()
        if symbol:
            updated_contract = settings.contract.model_copy(update={"active_symbol": symbol})
            updated_contract = updated_contract.model_validate(updated_contract.model_dump())
            settings = settings.model_copy(update={"contract": updated_contract})

        feed = HistoricalFileDataFeed(Path(data_path), symbol=settings.contract.active_root)
        bars = feed.load_bars()
        run_tag = datetime.now(ET_ZONE).strftime("%Y%m%d_%H%M%S")

        if ab_sweep:
            results = run_regime_ab_comparison(bars, settings, run_prefix=f"dash_{run_tag}")
            rows = [to_json_safe(asdict(m)) for m in results.values()]
            with self._lock:
                self._last_ab_results = rows
            self.record_event(
                "backtest_ab_completed",
                {"data_path": data_path, "bars": len(bars), "modes": len(rows)},
                timestamp=self._clock.now(),
            )
            return {"mode": "ab", "bars": len(bars), "results": rows}

        bt = build_backtester(settings)
        metrics: BacktestMetrics = bt.run(bars, run_id=f"dash_{run_tag}")
        result_dict = to_json_safe(asdict(metrics))
        with self._lock:
            self._last_backtest_result = result_dict
        self.record_event(
            "backtest_completed",
            {
                "data_path": data_path,
                "bars": len(bars),
                "total_trades": metrics.total_trades,
                "net_pnl_usd": metrics.net_pnl_usd,
            },
            timestamp=self._clock.now(),
        )
        return {"mode": "single", "bars": len(bars), "result": result_dict}

    def get_overview(self) -> dict[str, Any]:
        """Build complete dashboard telemetry payload for /api/overview and SSE."""
        settings = self.load_current_settings()
        status = self.get_status()
        now = self._clock.now()

        fills, daily_pnl_map = self._load_recent_jsonl_fills_and_daily_pnl(settings)
        cf_rows, cf_summary = self._load_counterfactuals(settings)

        with self._lock:
            orch = self._orchestrator
            positions: list[dict[str, Any]] = []
            active_fvgs: list[dict[str, Any]] = []
            regime_snap = {
                "state": RegimeState.NEUTRAL.value,
                "ha_body_ratio": None,
                "ha_upper_wick_ratio": None,
                "ha_lower_wick_ratio": None,
                "ema_value": None,
                "htf_bars_seen": 0,
                "warmed_up": False,
            }
            realized_pnl = 0.0
            unrealized_pnl = 0.0
            consec_losses = 0
            feed_stale = False

            regime_by_symbol: dict[str, dict[str, Any]] = {}
            if orch is not None:
                broker = orch._broker
                realized_pnl = round(broker.daily_realized_pnl_usd(), 2)
                unrealized_pnl = round(broker.daily_unrealized_pnl_usd(), 2)
                consec_losses = broker.consecutive_losses()
                feed_stale = orch.is_feed_stale(now)

                snap = orch._regime_filter.current_snapshot()
                regime_snap = to_json_safe(asdict(snap))

                for root_sym in settings.contract.symbol:
                    sym_snap = (
                        orch.regime_snapshot_for(root_sym)
                        if hasattr(orch, "regime_snapshot_for")
                        else snap
                    )
                    regime_by_symbol[root_sym] = to_json_safe(asdict(sym_snap))

                all_fvgs = (
                    orch.all_active_fvgs()
                    if hasattr(orch, "all_active_fvgs")
                    else [(settings.contract.active_root, z) for z in orch._strategy.active_fvgs()]
                )
                active_fvgs = [
                    {
                        "symbol": fvg_root,
                        "fvg_id": z.fvg_id,
                        "direction": z.direction.value,
                        "bottom": float(z.bottom),
                        "top": float(z.top),
                        "size_ticks": int((z.top - z.bottom) / settings.contract.tick_size_for(fvg_root)),
                        "created_at": z.created_at.isoformat(),
                    }
                    for fvg_root, z in all_fvgs
                ]

                for pos in broker.open_positions():
                    q = self._live_quotes.get(pos.symbol, {})
                    mark = q.get("bid") if pos.side.value == "BUY" else q.get("ask")
                    if mark is None:
                        mark = q.get("mark", float(pos.entry_price))
                    pts = (mark - float(pos.entry_price)) if pos.side.value == "BUY" else (float(pos.entry_price) - mark)
                    pv = settings.contract.point_value_for(pos.symbol)
                    positions.append(
                        {
                            "order_id": pos.order_id,
                            "symbol": pos.symbol,
                            "side": pos.side.value,
                            "quantity": pos.quantity,
                            "entry_price": float(pos.entry_price),
                            "mark_price": float(mark),
                            "stop_loss": float(pos.stop_loss),
                            "take_profit": float(pos.take_profit),
                            "breakeven_armed": pos.breakeven_armed,
                            "trailing_armed": pos.trailing_armed,
                            "unrealized_pnl_usd": round(pts * pv * pos.quantity, 2),
                            "opened_at": pos.opened_at.isoformat(),
                        }
                    )

            # Build SPX & QQQ Futures Radar (ALL configured symbols actively tracked & traded)
            radar: list[dict[str, Any]] = []
            for root_sym, spec in settings.contract.symbol.items():
                resolved_code = settings.contract.resolve_contract_symbol(now, symbol=root_sym)
                q = self._live_quotes.get(resolved_code) or self._live_quotes.get(root_sym) or {}
                sym_reg = regime_by_symbol.get(root_sym, {"state": RegimeState.NEUTRAL.value})
                sym_fvg_count = (
                    len(orch.active_fvgs_for(root_sym))
                    if orch is not None and hasattr(orch, "active_fvgs_for")
                    else sum(1 for z in active_fvgs if z.get("symbol") == root_sym)
                )
                radar.append(
                    {
                        "root": root_sym,
                        "resolved_symbol": resolved_code,
                        "label": SPX_QQQ_LABELS.get(root_sym, f"{root_sym} Cash-Settled Future"),
                        "exchange": settings.contract.exchange_for(root_sym),
                        "tick_size": float(spec.tick_size),
                        "point_value": settings.contract.point_value_for(root_sym),
                        "tick_value_usd": round(float(spec.tick_size) * settings.contract.point_value_for(root_sym), 2),
                        "active": True,
                        "mark": q.get("mark"),
                        "bid": q.get("bid"),
                        "ask": q.get("ask"),
                        "regime_state": sym_reg["state"] if orch is not None else "STANDBY",
                        "active_fvg_count": sym_fvg_count,
                    }
                )

            events_snapshot = list(self._events)[-80:]
            last_bt = self._last_backtest_result
            last_ab = list(self._last_ab_results)
            total_live_bars = sum(len(buf) for buf in self._live_bars.values())

        # Merge today's live broker PnL into calendar map
        today_et = compute_trading_date_et(
            now,
            tz_name=settings.logging.timezone,
            rollover_time_et=settings.logging.rollover_time_et,
        ).isoformat()
        if today_et in daily_pnl_map:
            daily_pnl_map[today_et]["unrealized_pnl"] = unrealized_pnl
        elif realized_pnl != 0.0 or unrealized_pnl != 0.0:
            daily_pnl_map[today_et] = {
                "date": today_et,
                "net_pnl": realized_pnl,
                "unrealized_pnl": unrealized_pnl,
                "trades": 0,
                "wins": 0,
                "losses": 0,
            }

        # Aggregate KPI stats from logged exit fills & opening balance
        opening_balance = settings.broker.paper_starting_balance_usd
        exit_fills = [f for f in fills if f.get("is_exit")]
        total_closed = len(exit_fills)
        wins = sum(1 for f in exit_fills if float(f.get("realized_pnl_usd") or 0.0) > 0)
        win_rate = round((wins / total_closed) * 100.0, 1) if total_closed else 0.0
        total_day_pnl = round(realized_pnl + unrealized_pnl, 2)
        if total_day_pnl == 0.0 and today_et in daily_pnl_map:
            total_day_pnl = round(float(daily_pnl_map[today_et].get("net_pnl", 0.0)), 2)

        # Compute cumulative PnL, equity, high-water mark, and drawdown % across ET trading dates
        cum_pnl_from_logs = round(
            sum(float(d.get("net_pnl", 0.0)) for d in daily_pnl_map.values()),
            2,
        )
        running_eq = opening_balance
        hwm_usd = opening_balance
        for tdate_key in sorted(daily_pnl_map.keys()):
            running_eq += float(daily_pnl_map[tdate_key].get("net_pnl", 0.0))
            hwm_usd = max(hwm_usd, running_eq)

        if orch is not None and hasattr(orch, "_broker"):
            broker_eq = orch._broker.account_equity_usd()
            if settings.broker.execution_mode == ExecutionMode.LIVE and broker_eq > 0.0:
                account_equity_usd = broker_eq
                hwm_usd = max(hwm_usd, account_equity_usd)
            else:
                account_equity_usd = round(opening_balance + cum_pnl_from_logs + unrealized_pnl, 2)
                hwm_usd = max(hwm_usd, account_equity_usd)
        else:
            account_equity_usd = round(opening_balance + cum_pnl_from_logs + unrealized_pnl, 2)
            hwm_usd = max(hwm_usd, account_equity_usd)

        session_open_eq = max(account_equity_usd - total_day_pnl, 0.01)
        day_return_pct = round((total_day_pnl / session_open_eq) * 100.0, 2) if opening_balance > 0 else 0.0
        cum_pnl_usd = round(account_equity_usd - opening_balance, 2)
        cum_return_pct = round((cum_pnl_usd / opening_balance) * 100.0, 2) if opening_balance > 0 else 0.0
        drawdown_pct = round(((hwm_usd - account_equity_usd) / hwm_usd) * 100.0, 2) if hwm_usd > 0 else 0.0

        kill_switch_pct = min(
            100.0,
            round(
                max(0.0, -total_day_pnl) / max(settings.risk.max_daily_loss_usd, 1.0) * 100.0,
                1,
            ),
        )
        kill_switch_tripped = (
            total_day_pnl <= -settings.risk.max_daily_loss_usd
            or consec_losses >= settings.risk.max_consecutive_losses
        )

        return {
            "status": status,
            "kpi": {
                "starting_balance_usd": round(opening_balance, 2),
                "account_equity_usd": account_equity_usd,
                "high_water_mark_usd": round(hwm_usd, 2),
                "drawdown_pct": drawdown_pct,
                "cumulative_pnl_usd": cum_pnl_usd,
                "cumulative_return_pct": cum_return_pct,
                "day_pnl_usd": total_day_pnl,
                "day_return_pct": day_return_pct,
                "realized_pnl_usd": realized_pnl,
                "unrealized_pnl_usd": unrealized_pnl,
                "win_rate_pct": win_rate,
                "closed_trades": total_closed,
                "open_positions": len(positions),
                "consecutive_losses": consec_losses,
                "max_consecutive_losses": settings.risk.max_consecutive_losses,
                "max_daily_loss_usd": settings.risk.max_daily_loss_usd,
                "kill_switch_pct": kill_switch_pct,
                "kill_switch_tripped": kill_switch_tripped,
                "feed_stale": feed_stale,
                "active_fvg_count": len(active_fvgs),
                "live_bars_count": total_live_bars,
                "filter_value_added_usd": cf_summary["filter_value_added_usd"],
            },
            "regime": regime_snap,
            "regime_by_symbol": regime_by_symbol,
            "radar": radar,
            "active_fvgs": active_fvgs,
            "positions": positions,
            "recent_fills": fills[:30],
            "counterfactuals": cf_rows[:30],
            "counterfactual_summary": cf_summary,
            "daily_calendar": daily_pnl_map,
            "events": events_snapshot,
            "config": self.settings_to_structured_dict(),
            "datasets": self.list_historical_datasets(),
            "last_backtest": last_bt,
            "last_ab_results": last_ab,
        }
