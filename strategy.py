"""Stateful raw-LTF FVG + Doji reversal state machine gated by RegimeState."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
from decimal import Decimal

from config import ContractConfig, StrategyConfig
from protocols import (
    Bar,
    EventLoggerProtocol,
    FVGDirection,
    FVGZone,
    RegimeSnapshot,
    RegimeState,
    RejectedCandidate,
    RejectionReason,
    Side,
    StrategyEvaluation,
    TradeSignal,
    ceil_tick,
    floor_tick,
    to_ticks,
)


class FVGDojiEngine:
    """3-stage raw-LTF FVG + Doji engine with zero lookahead and exact tick math.

    Evaluation sequence on each raw LTF bar close:
        1. Session boundary gap check (reset 3-candle pattern buffer on gaps)
        2. Expire aged FVGs
        3. Invalidate breached FVGs
        4. Check Doji mitigation against previously active FVGs (newest-first)
        5. Detect and register newly formed 3-candle FVGs
    """

    def __init__(
        self,
        strategy_config: StrategyConfig,
        contract_config: ContractConfig,
        logger: EventLoggerProtocol | None = None,
        symbol: str | None = None,
    ) -> None:
        self._cfg = strategy_config
        self._contract = contract_config
        self._logger = logger
        self._symbol = symbol or contract_config.active_root

        self._tick_size: Decimal = contract_config.tick_size_for(self._symbol)
        self._min_stop_ticks, self._max_stop_ticks = contract_config.stop_bounds_for(
            self._symbol,
            default_min=strategy_config.min_stop_ticks,
            default_max=strategy_config.max_stop_ticks,
        )
        self._min_fvg_ticks, self._max_fvg_ticks = contract_config.fvg_bounds_for(
            self._symbol,
            default_min=strategy_config.min_fvg_ticks,
            default_max=strategy_config.max_fvg_ticks,
        )
        self._expected_delta = timedelta(minutes=strategy_config.ltf_minutes)

        self._bar_idx: int = 0
        self._fvg_seq: int = 0
        self._signal_seq: int = 0
        self._last_bar_ts: datetime | None = None
        self._last_regime_state: RegimeState | None = None

        self._recent_bars: deque[Bar] = deque(maxlen=3)
        self._active_fvgs: list[FVGZone] = []

    def active_fvgs(self) -> tuple[FVGZone, ...]:
        """Return immutable snapshot of currently active FVG zones."""
        return tuple(self._active_fvgs)

    def reset(self) -> None:
        """Clear all bar buffers, counters, and active FVGs."""
        self._bar_idx = 0
        self._fvg_seq = 0
        self._signal_seq = 0
        self._last_bar_ts = None
        self._last_regime_state = None
        self._recent_bars.clear()
        self._active_fvgs.clear()

    def _log(self, event_type: str, payload: dict[str, object], ts: datetime) -> None:
        if self._logger is not None:
            self._logger.log(event_type, payload, timestamp=ts)

    def _is_doji(self, bar: Bar) -> tuple[bool, float]:
        min_range = Decimal(self._cfg.min_doji_range_ticks) * self._tick_size
        bar_range = bar.range_size
        if bar_range < min_range or bar_range <= Decimal("0"):
            return False, 1.0
        body_ratio_dec = bar.body_size / bar_range
        max_ratio_dec = Decimal(str(self._cfg.doji_body_ratio))
        return body_ratio_dec <= max_ratio_dec, float(body_ratio_dec)

    @staticmethod
    def _doji_confirms_direction(bar: Bar, side: Side) -> bool:
        """Return True if the Doji closes in the upper half for BUY or lower half for SELL."""
        bar_range = bar.range_size
        if bar_range <= Decimal("0"):
            return False
        if side == Side.BUY:
            return Decimal("2") * (bar.close - bar.low) >= bar_range
        return Decimal("2") * (bar.high - bar.close) >= bar_range

    def _build_signal(
        self,
        bar: Bar,
        fvg: FVGZone,
        doji_body_ratio: float,
        regime: RegimeSnapshot,
    ) -> TradeSignal:
        self._signal_seq += 1
        signal_id = f"SIG-{self._signal_seq:06d}"
        tick = self._tick_size
        buffer_pts = Decimal(self._cfg.sl_buffer_ticks) * tick
        rr = Decimal(str(self._cfg.risk_reward))
        signal_price = bar.close

        if fvg.direction == FVGDirection.BULLISH:
            side = Side.BUY
            raw_sl = min(bar.low, fvg.bottom) - buffer_pts
            stop_loss = floor_tick(raw_sl, tick)
            risk_pts = signal_price - stop_loss
            take_profit = floor_tick(signal_price + (risk_pts * rr), tick)
        else:
            side = Side.SELL
            raw_sl = max(bar.high, fvg.top) + buffer_pts
            stop_loss = ceil_tick(raw_sl, tick)
            risk_pts = stop_loss - signal_price
            take_profit = ceil_tick(signal_price - (risk_pts * rr), tick)

        stop_distance_ticks = to_ticks(abs(signal_price - stop_loss), tick)

        return TradeSignal(
            signal_id=signal_id,
            timestamp=bar.timestamp,
            symbol=bar.symbol or self._symbol,
            side=side,
            signal_price=signal_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            stop_distance_ticks=stop_distance_ticks,
            fvg_id=fvg.fvg_id,
            fvg_bottom=fvg.bottom,
            fvg_top=fvg.top,
            fvg_age_bars=self._bar_idx - fvg.created_idx,
            doji_body_ratio=round(doji_body_ratio, 6),
            regime_snapshot=regime,
        )

    def on_bar(self, bar: Bar, regime: RegimeSnapshot) -> StrategyEvaluation:
        """Evaluate one closed raw LTF bar following strict per-bar ordering."""
        # 1. Session boundary / gap check
        if self._last_bar_ts is not None:
            delta = bar.timestamp - self._last_bar_ts
            if delta > self._expected_delta or delta <= timedelta(0):
                self._recent_bars.clear()

        if (
            self._cfg.clear_fvgs_on_regime_flip
            and self._last_regime_state in (RegimeState.BULLISH, RegimeState.BEARISH)
            and regime.state in (RegimeState.BULLISH, RegimeState.BEARISH)
            and regime.state != self._last_regime_state
        ):
            self._active_fvgs.clear()

        # 2. Zone expiration
        surviving_after_expiry: list[FVGZone] = []
        for fvg in self._active_fvgs:
            age = self._bar_idx - fvg.created_idx
            if age > self._cfg.max_fvg_age_bars:
                self._log(
                    "fvg_expired",
                    {
                        "symbol": bar.symbol or self._symbol,
                        "fvg_id": fvg.fvg_id,
                        "direction": fvg.direction.value,
                        "age_bars": age,
                    },
                    bar.timestamp,
                )
            else:
                surviving_after_expiry.append(fvg)
        self._active_fvgs = surviving_after_expiry

        # 3. Zone invalidation
        surviving_after_invalidation: list[FVGZone] = []
        for fvg in self._active_fvgs:
            invalidated = (
                fvg.direction == FVGDirection.BULLISH and bar.close < fvg.bottom
            ) or (fvg.direction == FVGDirection.BEARISH and bar.close > fvg.top)
            if invalidated:
                self._log(
                    "fvg_invalidated",
                    {
                        "symbol": bar.symbol or self._symbol,
                        "fvg_id": fvg.fvg_id,
                        "direction": fvg.direction.value,
                        "close": bar.close,
                        "bottom": fvg.bottom,
                        "top": fvg.top,
                    },
                    bar.timestamp,
                )
            else:
                surviving_after_invalidation.append(fvg)
        self._active_fvgs = surviving_after_invalidation

        # 4. Doji confirmation & zone mitigation against previously active FVGs only
        emitted_signal: TradeSignal | None = None
        rejected_candidates: list[RejectedCandidate] = []

        is_doji, doji_ratio = self._is_doji(bar)
        if is_doji and self._active_fvgs:
            matched_bull: list[FVGZone] = []
            matched_bear: list[FVGZone] = []

            # Scan newest-first across the unified active FVG list
            for fvg in reversed(self._active_fvgs):
                if (
                    fvg.direction == FVGDirection.BULLISH
                    and bar.low <= fvg.top
                    and bar.close >= fvg.bottom
                ):
                    matched_bull.append(fvg)
                elif (
                    fvg.direction == FVGDirection.BEARISH
                    and bar.high >= fvg.bottom
                    and bar.close <= fvg.top
                ):
                    matched_bear.append(fvg)

            if matched_bull and matched_bear:
                self._log(
                    "signal_rejected",
                    {
                        "reason": RejectionReason.CONFLICTING_FVG.value,
                        "bull_fvg_id": matched_bull[0].fvg_id,
                        "bear_fvg_id": matched_bear[0].fvg_id,
                    },
                    bar.timestamp,
                )
            elif matched_bull or matched_bear:
                target_fvg = matched_bull[0] if matched_bull else matched_bear[0]
                candidate_sig = self._build_signal(bar, target_fvg, doji_ratio, regime)

                # Regime gate
                regime_rejection: RejectionReason | None = None
                if regime.state == RegimeState.NEUTRAL:
                    regime_rejection = RejectionReason.REGIME_NEUTRAL
                elif candidate_sig.side == Side.BUY and regime.state not in (
                    RegimeState.BULLISH,
                    RegimeState.ANY,
                ):
                    regime_rejection = RejectionReason.REGIME_MISMATCH
                elif candidate_sig.side == Side.SELL and regime.state not in (
                    RegimeState.BEARISH,
                    RegimeState.ANY,
                ):
                    regime_rejection = RejectionReason.REGIME_MISMATCH

                if regime_rejection is not None:
                    details = f"regime={regime.state.value} side={candidate_sig.side.value}"
                    rejected_candidates.append(
                        RejectedCandidate(
                            signal=candidate_sig,
                            reason=regime_rejection,
                            details=details,
                        )
                    )
                    self._log(
                        "signal_rejected",
                        {
                            "symbol": candidate_sig.symbol,
                            "signal_id": candidate_sig.signal_id,
                            "fvg_id": target_fvg.fvg_id,
                            "reason": regime_rejection.value,
                            "details": details,
                        },
                        bar.timestamp,
                    )
                elif (
                    self._cfg.require_directional_doji
                    and not self._doji_confirms_direction(bar, candidate_sig.side)
                ):
                    close_pos = float((bar.close - bar.low) / bar.range_size) if bar.range_size > Decimal("0") else 0.5
                    details = (
                        f"side={candidate_sig.side.value} doji close_pos={close_pos:.2f} "
                        f"failed directional rejection"
                    )
                    rejected_candidates.append(
                        RejectedCandidate(
                            signal=candidate_sig,
                            reason=RejectionReason.DOJI_DIRECTION_MISMATCH,
                            details=details,
                        )
                    )
                    self._log(
                        "signal_rejected",
                        {
                            "symbol": candidate_sig.symbol,
                            "signal_id": candidate_sig.signal_id,
                            "fvg_id": target_fvg.fvg_id,
                            "reason": RejectionReason.DOJI_DIRECTION_MISMATCH.value,
                            "details": details,
                        },
                        bar.timestamp,
                    )
                elif (
                    candidate_sig.stop_distance_ticks < self._min_stop_ticks
                    or candidate_sig.stop_distance_ticks > self._max_stop_ticks
                ):
                    details = (
                        f"stop_distance_ticks={candidate_sig.stop_distance_ticks} "
                        f"outside [{self._min_stop_ticks}, {self._max_stop_ticks}]"
                    )
                    rejected_candidates.append(
                        RejectedCandidate(
                            signal=candidate_sig,
                            reason=RejectionReason.STOP_DISTANCE_BOUNDS,
                            details=details,
                        )
                    )
                    self._log(
                        "signal_rejected",
                        {
                            "symbol": candidate_sig.symbol,
                            "signal_id": candidate_sig.signal_id,
                            "fvg_id": target_fvg.fvg_id,
                            "reason": RejectionReason.STOP_DISTANCE_BOUNDS.value,
                            "details": details,
                        },
                        bar.timestamp,
                    )
                else:
                    # Valid signal: consume the triggered FVG immediately (single-use)
                    self._active_fvgs = [
                        z for z in self._active_fvgs if z.fvg_id != target_fvg.fvg_id
                    ]
                    emitted_signal = candidate_sig
                    self._log(
                        "signal_triggered",
                        {
                            "symbol": candidate_sig.symbol,
                            "signal_id": candidate_sig.signal_id,
                            "fvg_id": target_fvg.fvg_id,
                            "side": candidate_sig.side.value,
                            "signal_price": candidate_sig.signal_price,
                            "stop_loss": candidate_sig.stop_loss,
                            "take_profit": candidate_sig.take_profit,
                            "stop_distance_ticks": candidate_sig.stop_distance_ticks,
                            "regime_state": regime.state.value,
                        },
                        bar.timestamp,
                    )

        # 5. FVG detection on contiguous 3-candle pattern (after mitigation checks)
        self._recent_bars.append(bar)
        if len(self._recent_bars) == 3:
            b0, _b1, b2 = self._recent_bars[0], self._recent_bars[1], self._recent_bars[2]
            min_gap = Decimal(self._min_fvg_ticks) * self._tick_size
            max_gap = (
                Decimal(self._max_fvg_ticks) * self._tick_size
                if self._max_fvg_ticks > 0
                else None
            )

            bull_gap = b2.low - b0.high
            bear_gap = b0.low - b2.high

            if bull_gap >= min_gap and (max_gap is None or bull_gap <= max_gap):
                self._fvg_seq += 1
                zone = FVGZone(
                    fvg_id=f"FVG-{self._fvg_seq:06d}",
                    direction=FVGDirection.BULLISH,
                    bottom=b0.high,
                    top=b2.low,
                    created_idx=self._bar_idx,
                    created_at=bar.timestamp,
                )
                self._active_fvgs.append(zone)
                self._log(
                    "fvg_created",
                    {
                        "symbol": bar.symbol or self._symbol,
                        "fvg_id": zone.fvg_id,
                        "direction": zone.direction.value,
                        "bottom": zone.bottom,
                        "top": zone.top,
                        "size_ticks": to_ticks(zone.size, self._tick_size),
                    },
                    bar.timestamp,
                )
            elif bear_gap >= min_gap and (max_gap is None or bear_gap <= max_gap):
                self._fvg_seq += 1
                zone = FVGZone(
                    fvg_id=f"FVG-{self._fvg_seq:06d}",
                    direction=FVGDirection.BEARISH,
                    bottom=b2.high,
                    top=b0.low,
                    created_idx=self._bar_idx,
                    created_at=bar.timestamp,
                )
                self._active_fvgs.append(zone)
                self._log(
                    "fvg_created",
                    {
                        "symbol": bar.symbol or self._symbol,
                        "fvg_id": zone.fvg_id,
                        "direction": zone.direction.value,
                        "bottom": zone.bottom,
                        "top": zone.top,
                        "size_ticks": to_ticks(zone.size, self._tick_size),
                    },
                    bar.timestamp,
                )

        self._last_bar_ts = bar.timestamp
        self._last_regime_state = regime.state
        self._bar_idx += 1

        return StrategyEvaluation(signal=emitted_signal, rejected=tuple(rejected_candidates))
