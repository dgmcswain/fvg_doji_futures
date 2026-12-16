"""Pre-trade risk guardrails, RTH session filtering, auto-flatten, and position sizing."""

from __future__ import annotations

import math
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

from config import ContractConfig, RiskConfig, SizingMode
from protocols import (
    ClockProtocol,
    EventLoggerProtocol,
    RejectionReason,
    TradeSignal,
)


class RiskManager:
    """Enforces session windows, kill-switches, contract sizing, and CME auto-flatten."""

    def __init__(
        self,
        risk_config: RiskConfig,
        contract_config: ContractConfig,
        clock: ClockProtocol,
        logger: EventLoggerProtocol | None = None,
    ) -> None:
        self._cfg = risk_config
        self._contract = contract_config
        self._clock = clock
        self._logger = logger
        self._tz = ZoneInfo(risk_config.timezone)

    def _to_local_time(self, ts: datetime) -> time:
        aware = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        return aware.astimezone(self._tz).time()

    def is_in_session(self, now: datetime) -> bool:
        """Return True if now falls within the allowed trading window.

        When ``allow_24h_trading`` is enabled, entries are permitted around the clock
        across CME Globex + RTH except during the pre-halt/maintenance window
        ``[auto_flatten_et, 18:00 ET)``.
        """
        if self._cfg.allow_24h_trading:
            return not self.should_flatten(now)
        local_t = self._to_local_time(now)
        return self._cfg.session_start_et <= local_t <= self._cfg.session_end_et

    def should_flatten(self, now: datetime) -> bool:
        """Return True during the CME pre-maintenance flatten window [auto_flatten_et, 18:00)."""
        local_t = self._to_local_time(now)
        return self._cfg.auto_flatten_et <= local_t < time(18, 0)

    def is_halted(
        self,
        daily_realized_pnl_usd: float,
        daily_unrealized_pnl_usd: float,
        consecutive_losses: int,
    ) -> bool:
        """Return True if daily PnL or consecutive loss kill-switch is breached."""
        total_pnl = daily_realized_pnl_usd + daily_unrealized_pnl_usd
        if total_pnl <= -self._cfg.max_daily_loss_usd:
            return True
        if consecutive_losses >= self._cfg.max_consecutive_losses:
            return True
        return False

    def compute_contract_size(self, signal: TradeSignal) -> int:
        """Calculate integer contract quantity using FIXED or RISK_USD sizing."""
        if self._cfg.sizing_mode == SizingMode.FIXED:
            return self._cfg.fixed_contracts

        stop_distance_pts = float(abs(signal.signal_price - signal.stop_loss))
        point_value = self._contract.point_value_for(signal.symbol) if signal.symbol else self._contract.point_value
        risk_per_contract_usd = stop_distance_pts * point_value
        if risk_per_contract_usd <= 0.0:
            return 0
        return max(0, int(math.floor(self._cfg.risk_per_trade_usd / risk_per_contract_usd)))

    def evaluate_signal(
        self,
        signal: TradeSignal,
        open_positions: int,
        daily_realized_pnl_usd: float,
        daily_unrealized_pnl_usd: float,
        consecutive_losses: int,
        now: datetime,
    ) -> tuple[int, RejectionReason | None, str]:
        """Validate all pre-trade risk guardrails and return (qty, rejection_reason, details)."""
        if not self.is_in_session(now):
            window_label = (
                "24h CME maintenance window"
                if self._cfg.allow_24h_trading
                else "RTH entry window"
            )
            details = f"timestamp {now.isoformat()} outside {window_label}"
            self._log_reject(signal, RejectionReason.OUTSIDE_SESSION_WINDOW, details, now)
            return 0, RejectionReason.OUTSIDE_SESSION_WINDOW, details

        if self.is_halted(daily_realized_pnl_usd, daily_unrealized_pnl_usd, consecutive_losses):
            total_pnl = daily_realized_pnl_usd + daily_unrealized_pnl_usd
            details = (
                f"kill-switch active: total_pnl=${total_pnl:.2f}, "
                f"consecutive_losses={consecutive_losses}"
            )
            self._log_reject(signal, RejectionReason.DAILY_KILL_SWITCH, details, now)
            return 0, RejectionReason.DAILY_KILL_SWITCH, details

        if open_positions >= self._cfg.max_concurrent_positions:
            details = f"open_positions={open_positions} >= max={self._cfg.max_concurrent_positions}"
            self._log_reject(signal, RejectionReason.MAX_CONCURRENT_POSITIONS, details, now)
            return 0, RejectionReason.MAX_CONCURRENT_POSITIONS, details

        qty = self.compute_contract_size(signal)
        if qty <= 0:
            details = (
                f"stop_distance_ticks={signal.stop_distance_ticks} exceeds "
                f"risk_per_trade_usd=${self._cfg.risk_per_trade_usd:.2f}"
            )
            self._log_reject(signal, RejectionReason.ZERO_CONTRACT_SIZE, details, now)
            return 0, RejectionReason.ZERO_CONTRACT_SIZE, details

        return qty, None, ""

    def _log_reject(
        self,
        signal: TradeSignal,
        reason: RejectionReason,
        details: str,
        ts: datetime,
    ) -> None:
        if self._logger is not None:
            self._logger.log(
                "signal_rejected",
                {
                    "signal_id": signal.signal_id,
                    "fvg_id": signal.fvg_id,
                    "reason": reason.value,
                    "details": details,
                },
                timestamp=ts,
            )
