"""Typed application configuration loaded from TOML and environment variables."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class RegimeMode(str, Enum):
    """Supported directional/chop regime filtering modes."""

    NONE = "NONE"
    EMA = "EMA"
    HTF_HA = "HTF_HA"
    HTF_HA_EMA = "HTF_HA_EMA"


class SizingMode(str, Enum):
    """Position sizing methodologies."""

    FIXED = "FIXED"
    RISK_USD = "RISK_USD"


class ExecutionMode(str, Enum):
    """Runtime execution modes."""

    PAPER = "paper"
    LIVE = "live"


CME_EQUITY_QUARTERLY_MONTHS: tuple[tuple[int, str], ...] = (
    (3, "H"),
    (6, "M"),
    (9, "U"),
    (12, "Z"),
)
_DATED_CONTRACT_RE = re.compile(r"^/?([A-Z0-9]+?)[FGHJKMNQUVXZ]\d{1,2}$")


def third_friday_of_month(year: int, month: int) -> date:
    """Return the 3rd Friday of the given year and month (CME equity index expiry)."""
    first_day = date(year, month, 1)
    days_to_first_friday = (4 - first_day.weekday()) % 7
    return first_day + timedelta(days=days_to_first_friday + 14)


def extract_root_symbol(symbol: str, known_roots: Iterable[str] | None = None) -> str:
    """Extract the futures root symbol (e.g., '/MESH27' -> 'MES', 'MNQZ26' -> 'MNQ')."""
    normalized = symbol.strip().upper().lstrip("/")
    roots = {r.upper().lstrip("/") for r in known_roots} if known_roots is not None else set()
    if normalized in roots:
        return normalized
    match = _DATED_CONTRACT_RE.match(normalized)
    if match:
        candidate = match.group(1)
        if not roots or candidate in roots:
            return candidate
    return normalized


def is_dated_contract(symbol: str, known_roots: Iterable[str] | None = None) -> bool:
    """Return True if symbol already carries an explicit futures month+year suffix."""
    normalized = symbol.strip().upper().lstrip("/")
    roots = {r.upper().lstrip("/") for r in known_roots} if known_roots is not None else set()
    if normalized in roots:
        return False
    return _DATED_CONTRACT_RE.match(normalized) is not None


def resolve_cme_front_month(
    root_symbol: str,
    as_of: date | datetime,
    roll_days_before_expiry: int = 8,
    year_digits: int = 2,
    prefix: str = "/",
    tz_name: str = "America/New_York",
) -> str:
    """Deterministically resolve the active CME quarterly front-month contract.

    Defaults to Schwab futures symbology: '/' + root + month_code + 2-digit year
    (e.g., '/MESH27', '/ESH27', '/MNQH27', '/NQH27').
    CME equity index futures follow H/M/U/Z quarterly expiration on the 3rd Friday
    of Mar/Jun/Sep/Dec, rolling ~8 calendar days prior.
    """
    raw = root_symbol.strip().upper()
    if is_dated_contract(raw):
        return raw if raw.startswith(prefix) else f"{prefix}{raw.lstrip('/')}"

    clean_root = raw.lstrip("/")
    if isinstance(as_of, datetime):
        as_of_date = (
            as_of.astimezone(ZoneInfo(tz_name)).date()
            if as_of.tzinfo is not None
            else as_of.date()
        )
    else:
        as_of_date = as_of

    modulus = 10**year_digits
    for year in (as_of_date.year, as_of_date.year + 1):
        for month, code in CME_EQUITY_QUARTERLY_MONTHS:
            expiry = third_friday_of_month(year, month)
            roll_date = expiry - timedelta(days=roll_days_before_expiry)
            if as_of_date < roll_date:
                year_suffix = f"{year % modulus:0{year_digits}d}"
                return f"{prefix}{clean_root}{code}{year_suffix}"

    raise RuntimeError(f"Unable to resolve CME front-month contract for {root_symbol!r}")


class SymbolSpec(BaseModel):
    """Per-symbol futures specification (tick size plus optional point value, exchange, stop and FVG bounds)."""

    tick_size: Decimal = Field(gt=Decimal("0"))
    point_value: float | None = Field(default=None, gt=0.0)
    exchange: str | None = Field(default=None, min_length=2)
    min_stop_ticks: int | None = Field(default=None, ge=1)
    max_stop_ticks: int | None = Field(default=None, ge=1)
    min_fvg_ticks: int | None = Field(default=None, ge=1)
    max_fvg_ticks: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_stop_bounds(self) -> SymbolSpec:
        if (
            self.min_stop_ticks is not None
            and self.max_stop_ticks is not None
            and self.min_stop_ticks > self.max_stop_ticks
        ):
            raise ValueError("symbol min_stop_ticks must be <= max_stop_ticks")
        if (
            self.min_fvg_ticks is not None
            and self.max_fvg_ticks is not None
            and self.max_fvg_ticks > 0
            and self.min_fvg_ticks > self.max_fvg_ticks
        ):
            raise ValueError("symbol min_fvg_ticks must be <= max_fvg_ticks")
        return self


class ContractConfig(BaseModel):
    """Futures root-symbol map (`symbol`: root -> tick size/spec) and dynamic contract roll rules."""

    symbol: dict[str, SymbolSpec] = Field(
        default_factory=lambda: {
            "MES": SymbolSpec(tick_size=Decimal("0.25"), point_value=5.0, exchange="CME"),
            "ES": SymbolSpec(tick_size=Decimal("0.25"), point_value=50.0, exchange="CME"),
            "MNQ": SymbolSpec(tick_size=Decimal("0.25"), point_value=2.0, exchange="CME"),
            "NQ": SymbolSpec(tick_size=Decimal("0.25"), point_value=20.0, exchange="CME"),
        },
        min_length=1,
    )
    active_symbol: str = Field(default="")
    roll_days_before_expiry: int = Field(default=8, ge=0, le=30)
    default_exchange: str = Field(default="CME", min_length=2)
    default_point_value: float = Field(default=5.0, gt=0.0)
    commission_per_side_usd: float = Field(default=0.72, ge=0.0)
    slippage_ticks: int = Field(default=1, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_symbol_map(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)

        top_tick = payload.pop("tick_size", None)
        top_pv = payload.pop("point_value", None)
        top_ex = payload.pop("exchange", None)

        if top_ex is not None and "default_exchange" not in payload:
            payload["default_exchange"] = top_ex
        if top_pv is not None and "default_point_value" not in payload:
            payload["default_point_value"] = top_pv

        raw_symbol = payload.get("symbol")

        if raw_symbol is None:
            if top_tick is not None or top_pv is not None or top_ex is not None:
                sym_name = extract_root_symbol(str(payload.get("active_symbol") or "MES"))
                payload["symbol"] = {
                    sym_name: {
                        "tick_size": top_tick if top_tick is not None else Decimal("0.25"),
                        "point_value": top_pv if top_pv is not None else payload.get("default_point_value", 5.0),
                        "exchange": top_ex if top_ex is not None else payload.get("default_exchange", "CME"),
                    }
                }
                payload.setdefault("active_symbol", sym_name)
        elif isinstance(raw_symbol, str):
            payload["symbol"] = {
                raw_symbol: {
                    "tick_size": top_tick if top_tick is not None else Decimal("0.25"),
                    "point_value": top_pv if top_pv is not None else payload.get("default_point_value", 5.0),
                    "exchange": top_ex if top_ex is not None else payload.get("default_exchange", "CME"),
                }
            }
            payload.setdefault("active_symbol", raw_symbol)
        elif isinstance(raw_symbol, dict):
            normalized: dict[str, Any] = {}
            for sym, spec in raw_symbol.items():
                if isinstance(spec, (str, int, float, Decimal)):
                    normalized[sym] = {"tick_size": Decimal(str(spec))}
                elif isinstance(spec, SymbolSpec):
                    normalized[sym] = spec
                elif isinstance(spec, dict):
                    normalized[sym] = spec
                else:
                    raise ValueError(f"Invalid symbol spec for {sym!r}: {spec!r}")
            payload["symbol"] = normalized

        return payload

    @model_validator(mode="after")
    def _validate_active_symbol(self) -> ContractConfig:
        if not self.symbol:
            raise ValueError("contract.symbol map must contain at least one symbol")
        if not self.active_symbol:
            self.active_symbol = next(iter(self.symbol))
        root = extract_root_symbol(self.active_symbol, self.symbol.keys())
        if self.active_symbol not in self.symbol and root not in self.symbol:
            raise ValueError(
                f"active_symbol {self.active_symbol!r} not found in contract.symbol map "
                f"{sorted(self.symbol.keys())}"
            )
        return self

    @property
    def symbols(self) -> tuple[str, ...]:
        """Return all configured root symbol keys from [contract.symbol]."""
        return tuple(self.symbol.keys())

    @property
    def active_root(self) -> str:
        """Return the configured root symbol key for active_symbol (e.g., 'MES')."""
        return extract_root_symbol(self.active_symbol, self.symbol.keys())

    @property
    def tick_size_map(self) -> dict[str, Decimal]:
        """Return a flat mapping of configured root symbol -> Decimal tick_size."""
        return {sym: spec.tick_size for sym, spec in self.symbol.items()}

    def resolve_contract_symbol(
        self,
        as_of: date | datetime,
        symbol: str | None = None,
        year_digits: int = 2,
        prefix: str = "/",
    ) -> str:
        """Dynamically derive the front-month Schwab CME contract code as of ``as_of``."""
        target = symbol or self.active_symbol
        if is_dated_contract(target, self.symbol.keys()):
            cleaned = target.strip().upper()
            return cleaned if cleaned.startswith(prefix) else f"{prefix}{cleaned.lstrip('/')}"
        root = extract_root_symbol(target, self.symbol.keys())
        return resolve_cme_front_month(
            root_symbol=root,
            as_of=as_of,
            roll_days_before_expiry=self.roll_days_before_expiry,
            year_digits=year_digits,
            prefix=prefix,
        )

    def spec_for(self, symbol: str | None = None) -> SymbolSpec:
        """Return SymbolSpec for a root or dated contract symbol (or active symbol if None)."""
        key = symbol or self.active_symbol
        if key in self.symbol:
            return self.symbol[key]
        root = extract_root_symbol(key, self.symbol.keys())
        if root in self.symbol:
            return self.symbol[root]
        raise KeyError(
            f"Unknown contract symbol {key!r}; configured symbols: {sorted(self.symbol.keys())}"
        )

    def tick_size_for(self, symbol: str | None = None) -> Decimal:
        """Return Decimal tick size for a configured symbol."""
        return self.spec_for(symbol).tick_size

    def point_value_for(self, symbol: str | None = None) -> float:
        """Return USD point value for a configured symbol."""
        pv = self.spec_for(symbol).point_value
        return pv if pv is not None else self.default_point_value

    def exchange_for(self, symbol: str | None = None) -> str:
        """Return exchange code for a configured symbol."""
        ex = self.spec_for(symbol).exchange
        return ex if ex is not None else self.default_exchange

    def stop_bounds_for(
        self,
        symbol: str | None = None,
        default_min: int = 4,
        default_max: int = 40,
    ) -> tuple[int, int]:
        """Return (min_stop_ticks, max_stop_ticks) for a symbol with strategy fallback defaults."""
        spec = self.spec_for(symbol)
        lo = spec.min_stop_ticks if spec.min_stop_ticks is not None else default_min
        hi = spec.max_stop_ticks if spec.max_stop_ticks is not None else default_max
        if lo > hi:
            raise ValueError(
                f"Resolved stop bounds [{lo}, {hi}] invalid for symbol {symbol or self.active_symbol!r}"
            )
        return lo, hi

    def fvg_bounds_for(
        self,
        symbol: str | None = None,
        default_min: int = 2,
        default_max: int = 0,
    ) -> tuple[int, int]:
        """Return (min_fvg_ticks, max_fvg_ticks) for a symbol (0 max = unlimited)."""
        spec = self.spec_for(symbol)
        lo = spec.min_fvg_ticks if spec.min_fvg_ticks is not None else default_min
        hi = spec.max_fvg_ticks if spec.max_fvg_ticks is not None else default_max
        if hi > 0 and lo > hi:
            raise ValueError(
                f"Resolved FVG bounds [{lo}, {hi}] invalid for symbol {symbol or self.active_symbol!r}"
            )
        return lo, hi

    @property
    def tick_size(self) -> Decimal:
        """Decimal tick size for the currently active contract symbol."""
        return self.tick_size_for(self.active_symbol)

    @property
    def point_value(self) -> float:
        """USD point value for the currently active contract symbol."""
        return self.point_value_for(self.active_symbol)

    @property
    def exchange(self) -> str:
        """Exchange code for the currently active contract symbol."""
        return self.exchange_for(self.active_symbol)

    @property
    def tick_value_usd(self) -> float:
        """Dollar value of a single tick movement per contract for the active symbol."""
        return float(self.tick_size) * self.point_value


class StrategyConfig(BaseModel):
    """Core raw-LTF FVG + Doji state-machine parameters."""

    ltf_minutes: int = Field(default=1, ge=1, le=60)
    min_fvg_ticks: int = Field(default=2, ge=1)
    max_fvg_ticks: int = Field(default=0, ge=0)
    max_fvg_age_bars: int = Field(default=30, ge=1)
    min_doji_range_ticks: int = Field(default=2, ge=1)
    doji_body_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    require_directional_doji: bool = Field(default=False)
    sl_buffer_ticks: int = Field(default=2, ge=0)
    risk_reward: float = Field(default=2.0, gt=0.0)
    min_stop_ticks: int = Field(default=4, ge=1)
    max_stop_ticks: int = Field(default=40, ge=1)
    clear_fvgs_on_regime_flip: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_stop_bounds(self) -> StrategyConfig:
        if self.min_stop_ticks > self.max_stop_ticks:
            raise ValueError("min_stop_ticks must be <= max_stop_ticks")
        if self.max_fvg_ticks > 0 and self.min_fvg_ticks > self.max_fvg_ticks:
            raise ValueError("min_fvg_ticks must be <= max_fvg_ticks")
        return self


class RegimeConfig(BaseModel):
    """HTF/LTF aggregation and Heikin-Ashi / EMA regime filter parameters."""

    mode: RegimeMode = Field(default=RegimeMode.HTF_HA)
    htf_minutes: int = Field(default=5, ge=1, le=240)
    ha_warmup_bars: int = Field(default=20, ge=1)
    ha_confirm_bars: int = Field(default=1, ge=1)
    ha_min_body_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    ha_max_opposing_wick_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    ema_filter_period: int = Field(default=50, ge=2)
    ema_timeframe: Literal["LTF", "HTF"] = Field(default="LTF")


class RiskConfig(BaseModel):
    """Position sizing, session hours, and hard risk guardrails."""

    sizing_mode: SizingMode = Field(default=SizingMode.RISK_USD)
    fixed_contracts: int = Field(default=1, ge=1)
    risk_per_trade_usd: float = Field(default=100.0, gt=0.0)
    max_daily_loss_usd: float = Field(default=300.0, gt=0.0)
    max_consecutive_losses: int = Field(default=3, ge=1)
    max_concurrent_positions: int = Field(default=1, ge=1)
    allow_24h_trading: bool = Field(default=False)
    timezone: str = Field(default="America/New_York")
    session_start_et: time = Field(default=time(9, 30))
    session_end_et: time = Field(default=time(15, 45))
    auto_flatten_et: time = Field(default=time(16, 45))

    @field_validator("session_start_et", "session_end_et", "auto_flatten_et", mode="before")
    @classmethod
    def _parse_hhmm(cls, value: Any) -> time:
        if isinstance(value, time):
            return value
        if isinstance(value, str):
            parts = value.strip().split(":")
            if len(parts) == 2:
                return time(int(parts[0]), int(parts[1]))
            if len(parts) == 3:
                return time(int(parts[0]), int(parts[1]), int(parts[2]))
        raise ValueError(f"Invalid HH:MM time value: {value!r}")

    @model_validator(mode="after")
    def _validate_session_order(self) -> RiskConfig:
        if self.allow_24h_trading:
            return self
        if self.session_start_et >= self.session_end_et:
            raise ValueError("session_start_et must be before session_end_et")
        if self.session_end_et >= self.auto_flatten_et:
            raise ValueError("session_end_et must be before auto_flatten_et")
        return self


class ExitConfig(BaseModel):
    """Dynamic trade exit controls: breakeven, trailing stop, regime-flip, and hard loss flatten."""

    breakeven_enabled: bool = Field(default=True)
    breakeven_trigger_r: float = Field(default=1.0, gt=0.0)
    breakeven_offset_ticks: int = Field(default=1, ge=0)
    trailing_stop_enabled: bool = Field(default=True)
    trailing_activation_r: float = Field(default=1.25, gt=0.0)
    trailing_distance_ticks: int = Field(default=6, ge=1)
    exit_on_regime_flip: bool = Field(default=True)
    exit_on_regime_neutral: bool = Field(default=False)
    hard_daily_loss_flatten: bool = Field(default=True)


class BrokerConfig(BaseModel):
    """Schwab WebSocket streaming and paper/live execution configuration."""

    execution_mode: ExecutionMode = Field(default=ExecutionMode.PAPER)
    live_trading_confirmed: bool = Field(default=False)
    paper_starting_balance_usd: float = Field(default=10000.0, gt=0.0)
    provider: Literal["schwab"] = Field(default="schwab")
    callback_url: str = Field(default="https://127.0.0.1", min_length=8)
    tokens_db: str = Field(default="~/.schwabdev/tokens.db", min_length=1)
    browser_profile_dir: Path = Field(default=Path("data/schwab_browser_profile"))
    headless_auth: bool = Field(default=False)
    stream_all_symbols: bool = Field(default=True)
    simulated_latency_ms: int = Field(default=50, ge=0)
    max_quote_staleness_sec: float = Field(default=5.0, gt=0.0)
    max_entry_drift_ticks: int = Field(default=6, ge=0)
    reconnect_backoff_sec: float = Field(default=2.0, gt=0.0)


class LoggingConfig(BaseModel):
    """Structured JSONL event logging with EST/ET date rollover."""

    log_dir: Path = Field(default=Path("logs"))
    filename_prefix: str = Field(default="trades", min_length=1)
    timezone: str = Field(default="America/New_York")
    rollover_time_et: time = Field(default=time(0, 0))

    @field_validator("rollover_time_et", mode="before")
    @classmethod
    def _parse_rollover(cls, value: Any) -> time:
        if isinstance(value, time):
            return value
        if isinstance(value, str):
            parts = value.strip().split(":")
            if len(parts) == 2:
                return time(int(parts[0]), int(parts[1]))
            if len(parts) == 3:
                return time(int(parts[0]), int(parts[1]), int(parts[2]))
        raise ValueError(f"Invalid rollover_time_et value: {value!r}")


class CounterfactualConfig(BaseModel):
    """Counterfactual shadow-trade persistence configuration."""

    enabled: bool = Field(default=True)
    output_dir: Path = Field(default=Path("data"))
    file_format: Literal["parquet", "csv"] = Field(default="parquet")
    filename_prefix: str = Field(default="counterfactual_trades", min_length=1)


class SchwabCredentials(BaseSettings):
    """Schwab OAuth credentials loaded strictly from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    schwab_app_key: str = Field(default="", alias="SCHWAB_APP_KEY")
    schwab_app_secret: SecretStr = Field(default=SecretStr(""), alias="SCHWAB_APP_SECRET")
    schwab_callback_url: str = Field(default="", alias="SCHWAB_CALLBACK_URL")
    schwab_token_file: str = Field(default="", alias="SCHWAB_TOKEN_FILE")
    schwab_account_id: str = Field(default="", alias="SCHWAB_ACCOUNT_ID")
    schwab_username: str = Field(default="", alias="SCHWAB_USERNAME")
    schwab_password: SecretStr = Field(default=SecretStr(""), alias="SCHWAB_PASSWORD")
    vip_credential_id: str = Field(default="", alias="VIP_CREDENTIAL_ID")
    vip_secret: SecretStr = Field(default=SecretStr(""), alias="VIP_SECRET")

    def has_credentials(self) -> bool:
        """Return True when both SCHWAB_APP_KEY and SCHWAB_APP_SECRET are populated."""
        return bool(
            self.schwab_app_key.strip() and self.schwab_app_secret.get_secret_value().strip()
        )

    def has_auto_auth_credentials(self) -> bool:
        """Return True when username, password, and Symantec VIP secret are all populated."""
        return bool(
            self.schwab_username.strip()
            and self.schwab_password.get_secret_value().strip()
            and self.vip_secret.get_secret_value().strip()
        )

    def resolved_tokens_db(self, default_path: str = "~/.schwabdev/tokens.db") -> Path:
        """Resolve expanded tokens.db path from SCHWAB_TOKEN_FILE or BrokerConfig default."""
        raw = self.schwab_token_file.strip() or default_path
        return Path(os.path.expanduser(raw))


class AppSettings(BaseSettings):
    """Top-level application settings sourced from config.toml + env/.env overrides."""

    model_config = SettingsConfigDict(
        toml_file="config.toml",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    contract: ContractConfig = Field(default_factory=ContractConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    regime: RegimeConfig = Field(default_factory=RegimeConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    exit: ExitConfig = Field(default_factory=ExitConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    counterfactual: CounterfactualConfig = Field(default_factory=CounterfactualConfig)
    credentials: SchwabCredentials = Field(default_factory=SchwabCredentials)

    @model_validator(mode="after")
    def _validate_timeframes(self) -> AppSettings:
        if self.regime.htf_minutes < self.strategy.ltf_minutes:
            raise ValueError("regime.htf_minutes must be >= strategy.ltf_minutes")
        if self.regime.htf_minutes % self.strategy.ltf_minutes != 0:
            raise ValueError("regime.htf_minutes must be an integer multiple of strategy.ltf_minutes")
        for sym in self.contract.symbol:
            self.contract.stop_bounds_for(
                sym,
                default_min=self.strategy.min_stop_ticks,
                default_max=self.strategy.max_stop_ticks,
            )
            self.contract.fvg_bounds_for(
                sym,
                default_min=self.strategy.min_fvg_ticks,
                default_max=self.strategy.max_fvg_ticks,
            )
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Prioritize init args > env vars > .env > config.toml."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings(
    toml_path: Path | str | None = None,
    env_file: Path | str | None = ".env",
) -> AppSettings:
    """Load validated AppSettings from a specific TOML path and optional .env file."""
    resolved_toml = Path(toml_path) if toml_path is not None else Path("config.toml")
    resolved_env = str(env_file) if env_file is not None else None

    class _DynamicAppSettings(AppSettings):
        model_config = SettingsConfigDict(
            toml_file=resolved_toml,
            env_file=resolved_env,
            env_file_encoding="utf-8",
            env_nested_delimiter="__",
            extra="ignore",
        )

    class _DynamicCreds(SchwabCredentials):
        model_config = SettingsConfigDict(
            env_file=resolved_env,
            env_file_encoding="utf-8",
            extra="ignore",
            populate_by_name=True,
        )

    creds = _DynamicCreds()
    return _DynamicAppSettings(credentials=creds)
