"""Concrete infrastructure adapters: clocks, ET-rolled JSONL logging, and counterfactual storage."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, TextIO
from zoneinfo import ZoneInfo

import pandas as pd

from config import CounterfactualConfig, LoggingConfig
from protocols import ClockProtocol, CounterfactualRecord


def compute_trading_date_et(
    timestamp: datetime,
    tz_name: str = "America/New_York",
    rollover_time_et: time = time(0, 0),
) -> date:
    """Compute the EST/ET log/data rollover date for a timezone-aware timestamp.

    When rollover_time_et is 00:00, follows standard America/New_York calendar dates.
    When rollover_time_et is non-midnight (e.g., 18:00 for CME Globex session open),
    timestamps at or after rollover_time_et advance to the next calendar date.
    """
    tz = ZoneInfo(tz_name)
    aware_ts = timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=timezone.utc)
    local_dt = aware_ts.astimezone(tz)
    if rollover_time_et != time(0, 0) and local_dt.time() >= rollover_time_et:
        return (local_dt + timedelta(days=1)).date()
    return local_dt.date()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


class SystemClock:
    """Wall-clock UTC time provider for paper and live execution."""

    def now(self) -> datetime:
        """Return current UTC datetime."""
        return datetime.now(timezone.utc)


class SimulatedClock:
    """Deterministic controllable clock for backtesting and unit tests."""

    def __init__(self, initial: datetime | None = None) -> None:
        self._now = initial or datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)

    def now(self) -> datetime:
        """Return current simulated UTC datetime."""
        return self._now

    def set(self, timestamp: datetime) -> None:
        """Set the simulated clock to an explicit timezone-aware timestamp."""
        self._now = (
            timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=timezone.utc)
        )

    def advance(self, delta: timedelta) -> datetime:
        """Advance the simulated clock by a timedelta and return the new time."""
        self._now = self._now + delta
        return self._now


class JsonlEventLogger:
    """Structured JSONL event logger with EST/ET date rollover file naming."""

    def __init__(self, config: LoggingConfig, clock: ClockProtocol) -> None:
        self._config = config
        self._clock = clock
        self._active_date: date | None = None
        self._active_path: Path | None = None
        self._file: TextIO | None = None

    @property
    def active_path(self) -> Path | None:
        """Return the currently open JSONL log file path, if any."""
        return self._active_path

    def _resolve_path(self, trading_date: date) -> Path:
        filename = f"{self._config.filename_prefix}_{trading_date.isoformat()}.jsonl"
        return self._config.log_dir / filename

    def _ensure_file_for_date(self, trading_date: date) -> TextIO:
        if self._file is not None and self._active_date == trading_date:
            return self._file
        self.close()
        self._config.log_dir.mkdir(parents=True, exist_ok=True)
        path = self._resolve_path(trading_date)
        self._file = path.open("a", encoding="utf-8")
        self._active_date = trading_date
        self._active_path = path
        return self._file

    def log(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        """Write one structured JSON line into the EST/ET date-rolled log file."""
        event_ts = timestamp if timestamp is not None else self._clock.now()
        trading_date = compute_trading_date_et(
            event_ts,
            tz_name=self._config.timezone,
            rollover_time_et=self._config.rollover_time_et,
        )
        handle = self._ensure_file_for_date(trading_date)
        record = {
            "timestamp": event_ts.isoformat(),
            "trading_date_et": trading_date.isoformat(),
            "event_type": event_type,
            **payload,
        }
        handle.write(json.dumps(record, default=_json_default) + "\n")
        handle.flush()

    def close(self) -> None:
        """Flush and close the currently active log file handle."""
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._active_date = None


class InMemoryEventLogger:
    """Side-effect-free event sink for unit tests and fast backtests."""

    def __init__(self, clock: ClockProtocol | None = None) -> None:
        self._clock = clock
        self.events: list[dict[str, Any]] = []

    def log(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        """Append structured event to the in-memory list."""
        ts = timestamp if timestamp is not None else (self._clock.now() if self._clock else None)
        self.events.append({"timestamp": ts, "event_type": event_type, **payload})

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        """Filter captured events by event_type."""
        return [e for e in self.events if e["event_type"] == event_type]

    def close(self) -> None:
        """No-op close for interface compatibility."""


def _counterfactual_to_row(record: CounterfactualRecord) -> dict[str, Any]:
    raw = asdict(record)
    for key, val in list(raw.items()):
        if isinstance(val, Decimal):
            raw[key] = float(val)
        elif isinstance(val, Enum):
            raw[key] = val.value
        elif isinstance(val, datetime):
            raw[key] = val.isoformat()
    return raw


class FileCounterfactualStore:
    """Persists resolved counterfactual trade datasets to Parquet or CSV in data/."""

    def __init__(
        self,
        config: CounterfactualConfig,
        logging_config: LoggingConfig | None = None,
        clock: ClockProtocol | None = None,
    ) -> None:
        self._config = config
        self._logging_config = logging_config or LoggingConfig()
        self._clock = clock or SystemClock()

    def save(
        self,
        records: list[CounterfactualRecord],
        trading_date: date | None = None,
        run_id: str | None = None,
    ) -> Path | None:
        """Persist counterfactual records to data/ using ET date or backtest run_id naming."""
        if not self._config.enabled or not records:
            return None

        self._config.output_dir.mkdir(parents=True, exist_ok=True)
        ext = self._config.file_format
        if run_id:
            filename = f"backtest_counterfactuals_{run_id}.{ext}"
        else:
            effective_date = trading_date or compute_trading_date_et(
                self._clock.now(),
                tz_name=self._logging_config.timezone,
                rollover_time_et=self._logging_config.rollover_time_et,
            )
            filename = f"{self._config.filename_prefix}_{effective_date.isoformat()}.{ext}"

        path = self._config.output_dir / filename
        new_df = pd.DataFrame([_counterfactual_to_row(r) for r in records])

        if path.exists():
            existing_df = pd.read_parquet(path) if ext == "parquet" else pd.read_csv(path)
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["signal_id", "fvg_id", "signal_timestamp"],
                keep="last",
            )
        else:
            combined = new_df

        if ext == "parquet":
            combined.to_parquet(path, index=False)
        else:
            combined.to_csv(path, index=False)
        return path


class InMemoryCounterfactualStore:
    """In-memory counterfactual store for deterministic unit tests."""

    def __init__(self) -> None:
        self.batches: list[tuple[date | None, str | None, list[CounterfactualRecord]]] = []

    @property
    def all_records(self) -> list[CounterfactualRecord]:
        """Return flattened list of all saved counterfactual records."""
        return [rec for _, _, batch in self.batches for rec in batch]

    def save(
        self,
        records: list[CounterfactualRecord],
        trading_date: date | None = None,
        run_id: str | None = None,
    ) -> Path | None:
        """Capture records in memory without touching disk."""
        if not records:
            return None
        self.batches.append((trading_date, run_id, list(records)))
        return None
