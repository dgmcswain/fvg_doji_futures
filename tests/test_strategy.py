"""Comprehensive pytest suite verifying strategy, regime, broker, risk, DI, logging, and counterfactuals."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from backtester import run_regime_ab_comparison
from broker import PaperBroker
from config import (
    AppSettings,
    BrokerConfig,
    ContractConfig,
    CounterfactualConfig,
    ExecutionMode,
    ExitConfig,
    LoggingConfig,
    RegimeConfig,
    RegimeMode,
    RiskConfig,
    SchwabCredentials,
    SizingMode,
    StrategyConfig,
    extract_root_symbol,
    load_settings,
    resolve_cme_front_month,
    third_friday_of_month,
)
from container import build_backtester, validate_runtime_safety
from counterfactual import CounterfactualTracker
from infrastructure import (
    FileCounterfactualStore,
    InMemoryCounterfactualStore,
    InMemoryEventLogger,
    JsonlEventLogger,
    SimulatedClock,
)
from main import TradingOrchestrator
from market_data import (
    HistoricalFileDataFeed,
    SchwabMarketDataFeed,
    TickBarBuilder,
)
from protocols import (
    Bar,
    BracketOrder,
    ExitReason,
    FVGDirection,
    QuoteTick,
    RegimeSnapshot,
    RegimeState,
    RejectionReason,
    Side,
    StrategyEvaluation,
    TradeSignal,
    TradeTick,
    ceil_tick,
    floor_tick,
    to_ticks,
)
from regime import (
    BarAggregator,
    CompositeRegimeFilter,
    EmaRegimeFilter,
    HeikinAshiRegimeFilter,
    NullRegimeFilter,
)
from risk_manager import RiskManager
from strategy import FVGDojiEngine

ET = ZoneInfo("America/New_York")


def _et(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=ET).astimezone(timezone.utc)


def _bar(
    ts: datetime,
    open_px: str,
    high_px: str,
    low_px: str,
    close_px: str,
    vol: int = 100,
    symbol: str = "MESZ6",
) -> Bar:
    return Bar(
        timestamp=ts,
        open=Decimal(open_px),
        high=Decimal(high_px),
        low=Decimal(low_px),
        close=Decimal(close_px),
        volume=vol,
        symbol=symbol,
    )


# ---------------------------------------------------------------------------
# 1. Config & Tick Math
# ---------------------------------------------------------------------------


def test_toml_config_loading(tmp_path: Path) -> None:
    toml_file = tmp_path / "custom.toml"
    toml_file.write_text(
        """
[contract]
active_symbol = "MNQ"

[contract.symbol]
MES = "0.25"
ES = { tick_size = "0.25", point_value = 50.0, exchange = "CME" }
MNQ = { tick_size = "0.25", point_value = 2.0, exchange = "CME" }
NQ = "0.25"

[strategy]
min_fvg_ticks = 3
risk_reward = 2.5

[regime]
mode = "HTF_HA_EMA"
htf_minutes = 15
""",
        encoding="utf-8",
    )
    settings = load_settings(toml_path=toml_file, env_file=None)
    assert settings.contract.active_symbol == "MNQ"
    assert settings.contract.active_root == "MNQ"
    assert settings.contract.tick_size_map == {
        "MES": Decimal("0.25"),
        "ES": Decimal("0.25"),
        "MNQ": Decimal("0.25"),
        "NQ": Decimal("0.25"),
    }
    assert settings.contract.tick_size == Decimal("0.25")
    assert settings.contract.point_value_for("ES") == 50.0
    assert settings.contract.point_value_for("ESH7") == 50.0
    assert settings.contract.point_value == 2.0
    assert settings.strategy.min_fvg_ticks == 3
    assert settings.regime.mode == RegimeMode.HTF_HA_EMA
    assert settings.regime.htf_minutes == 15

    # Unknown active_symbol must fail validation
    with pytest.raises(ValueError, match="not found in contract.symbol map"):
        ContractConfig(active_symbol="UNKNOWN", symbol={"MES": "0.25"})


def test_dynamic_cme_front_month_derivation_and_roll_boundaries() -> None:
    # 2026 quarterly 3rd Fridays: Mar 20, Jun 19, Sep 18, Dec 18
    assert third_friday_of_month(2026, 3) == date(2026, 3, 20)
    assert third_friday_of_month(2026, 12) == date(2026, 12, 18)

    # 8 days before Mar 20 -> Mar 12 roll date (Schwab '/' + root + month + 2-digit year)
    assert resolve_cme_front_month("MES", date(2026, 3, 11), roll_days_before_expiry=8) == "/MESH26"
    assert resolve_cme_front_month("MES", date(2026, 3, 12), roll_days_before_expiry=8) == "/MESM26"

    # 8 days before Dec 18 -> Dec 10 roll date (rolls into next year H27!)
    assert resolve_cme_front_month("MES", date(2026, 12, 9), roll_days_before_expiry=8) == "/MESZ26"
    assert resolve_cme_front_month("MES", date(2026, 12, 10), roll_days_before_expiry=8) == "/MESH27"
    assert resolve_cme_front_month("MNQ", date(2026, 12, 15), roll_days_before_expiry=8) == "/MNQH27"
    assert resolve_cme_front_month("ES", date(2026, 12, 15), roll_days_before_expiry=8) == "/ESH27"
    assert resolve_cme_front_month("NQ", date(2026, 12, 15), roll_days_before_expiry=8) == "/NQH27"

    # Explicit dated contract override is preserved and still resolves root specs
    assert extract_root_symbol("/MNQH27", {"MES", "ES", "MNQ", "NQ"}) == "MNQ"
    cfg = ContractConfig(active_symbol="/MNQZ26")
    assert cfg.active_root == "MNQ"
    assert cfg.point_value == 2.0
    assert cfg.resolve_contract_symbol(date(2026, 12, 15)) == "/MNQZ26"


@pytest.mark.asyncio
async def test_schwab_feed_subscribes_and_parses_levelone_and_chart_futures() -> None:
    class _StubSchwabStream:
        def __init__(self) -> None:
            self.receiver = None
            self.sent: list[dict[str, object]] = []
            self.stopped = False

        def start(self, receiver: object = None, **_kwargs: object) -> None:
            self.receiver = receiver

        def stop(self) -> None:
            self.stopped = True

        def level_one_futures(self, keys: list[str], fields: str, command: str = "SUBS") -> dict[str, object]:
            return {"service": "LEVELONE_FUTURES", "command": command, "keys": keys, "fields": fields}

        def chart_futures(self, keys: list[str], fields: str, command: str = "SUBS") -> dict[str, object]:
            return {"service": "CHART_FUTURES", "command": command, "keys": keys, "fields": fields}

        def send(self, req: dict[str, object]) -> None:
            self.sent.append(req)

    class _StubSchwabClient:
        def __init__(self) -> None:
            self.stream = _StubSchwabStream()

    client = _StubSchwabClient()
    clock = SimulatedClock(_et(2026, 12, 15, 9, 30))
    feed = SchwabMarketDataFeed(
        schwab_client=client,
        contract_config=ContractConfig(active_symbol="MES"),
        strategy_config=StrategyConfig(),
        broker_config=BrokerConfig(stream_all_symbols=True),
        clock=clock,
    )
    await feed.connect()
    try:
        assert feed.resolved_symbol == "/MESH27"
        assert set(feed.subscribed_symbols) == {"/MESH27", "/ESH27", "/MNQH27", "/NQH27"}
        assert len(client.stream.sent) == 2
        assert client.stream.sent[0]["service"] == "LEVELONE_FUTURES"
        assert client.stream.sent[1]["service"] == "CHART_FUTURES"

        # Parse LEVELONE_FUTURES WebSocket JSON frame
        t1_ms = int(_et(2026, 12, 15, 9, 30, 5).timestamp() * 1000)
        l1_events = feed.parse_message(
            json.dumps(
                {
                    "data": [
                        {
                            "service": "LEVELONE_FUTURES",
                            "timestamp": t1_ms,
                            "content": [
                                {"key": "/MESH27", "1": 5900.0, "2": 5900.25, "3": 5900.25, "4": 10, "5": 12, "9": 2, "10": t1_ms, "11": t1_ms}
                            ],
                        }
                    ]
                }
            )
        )
        assert isinstance(l1_events[0], QuoteTick)
        assert l1_events[0].bid == Decimal("5900.0")
        assert l1_events[0].ask == Decimal("5900.25")
        assert isinstance(l1_events[1], TradeTick)
        assert l1_events[1].price == Decimal("5900.25")

        # Parse CHART_FUTURES frames: first minute buffers (zero lookahead); second minute emits closed first bar
        m1_ms = int(_et(2026, 12, 15, 9, 30, 0).timestamp() * 1000)
        m2_ms = int(_et(2026, 12, 15, 9, 31, 0).timestamp() * 1000)
        assert (
            feed.parse_message(
                {
                    "data": [
                        {
                            "service": "CHART_FUTURES",
                            "timestamp": m1_ms,
                            "content": [{"key": "/MESH27", "1": m1_ms, "2": 5900.0, "3": 5902.0, "4": 5899.5, "5": 5901.5, "6": 250}],
                        }
                    ]
                }
            )
            == []
        )
        closed_events = feed.parse_message(
            {
                "data": [
                    {
                        "service": "CHART_FUTURES",
                        "timestamp": m2_ms,
                        "content": [{"key": "/MESH27", "1": m2_ms, "2": 5901.5, "3": 5903.0, "4": 5901.0, "5": 5902.5, "6": 180}],
                    }
                ]
            }
        )
        assert len(closed_events) == 1
        assert isinstance(closed_events[0], Bar)
        assert closed_events[0].timestamp == _et(2026, 12, 15, 9, 31, 0)
        assert closed_events[0].close == Decimal("5901.5")
    finally:
        await feed.disconnect()
        assert client.stream.stopped


def test_directional_tick_rounding_and_decimal_precision() -> None:
    tick = Decimal("0.25")
    assert floor_tick(Decimal("5000.12"), tick) == Decimal("5000.00")
    assert ceil_tick(Decimal("5000.12"), tick) == Decimal("5000.25")
    assert floor_tick(Decimal("5000.25"), tick) == Decimal("5000.25")
    assert ceil_tick(Decimal("5000.25"), tick) == Decimal("5000.25")
    # Exact Decimal avoids 0.7499999999999999 binary float drift
    assert to_ticks(Decimal("5001.00") - Decimal("5000.25"), tick) == 3


# ---------------------------------------------------------------------------
# 2. Strategy State Machine: FVG Lifecycle, Order, Doji, Conflicts, Gaps
# ---------------------------------------------------------------------------


def test_fvg_creation_doji_mitigation_and_single_use_consumption() -> None:
    cfg = StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=2, risk_reward=2.0, min_stop_ticks=4, max_stop_ticks=40)
    contract = ContractConfig(tick_size=Decimal("0.25"))
    logger = InMemoryEventLogger()
    engine = FVGDojiEngine(cfg, contract, logger=logger)
    bull = RegimeSnapshot(state=RegimeState.BULLISH)

    t0 = _et(2026, 12, 14, 9, 31)
    # 3-candle Bullish FVG: b0.high = 5000.00, b2.low = 5001.00 -> gap = 1.00 (4 ticks >= 2)
    b0 = _bar(t0, "4999.00", "5000.00", "4998.50", "4999.75")
    b1 = _bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25")
    b2 = _bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00")

    assert engine.on_bar(b0, bull).signal is None
    assert engine.on_bar(b1, bull).signal is None
    assert engine.on_bar(b2, bull).signal is None
    assert len(engine.active_fvgs()) == 1
    fvg = engine.active_fvgs()[0]
    assert fvg.direction == FVGDirection.BULLISH
    assert fvg.bottom == Decimal("5000.00")
    assert fvg.top == Decimal("5001.00")

    # Bar 3: Doji mitigating the Bullish FVG (low=5000.50 <= 5001.00, close=5001.50 >= 5000.00)
    # range = 2.00 (8 ticks >= 2), body = 0.25 -> ratio = 0.125 <= 0.15
    b3 = _bar(t0 + timedelta(minutes=3), "5001.25", "5002.50", "5000.50", "5001.50")
    ev3 = engine.on_bar(b3, bull)
    assert ev3.signal is not None
    sig = ev3.signal
    assert sig.side == Side.BUY
    assert sig.signal_price == Decimal("5001.50")
    # SL = floor(min(5000.50, 5000.00) - 2*0.25) = 4999.50 -> risk = 2.00 (8 ticks)
    assert sig.stop_loss == Decimal("4999.50")
    assert sig.stop_distance_ticks == 8
    # TP = floor(5001.50 + 2.00 * 2.0) = 5005.50
    assert sig.take_profit == Decimal("5005.50")
    # Consumed immediately (single-use)
    assert len(engine.active_fvgs()) == 0

    # Bar 4: Another Doji at same level must NOT re-trigger consumed gap
    b4 = _bar(t0 + timedelta(minutes=4), "5001.25", "5002.50", "5000.50", "5001.50")
    assert engine.on_bar(b4, bull).signal is None


def test_bar_cannot_self_trigger_fvg_it_just_created() -> None:
    """Strict per-bar ordering: mitigation runs BEFORE step 5 new-FVG detection."""
    cfg = StrategyConfig(min_fvg_ticks=2, doji_body_ratio=0.15)
    engine = FVGDojiEngine(cfg, ContractConfig())
    bull = RegimeSnapshot(state=RegimeState.BULLISH)

    t0 = _et(2026, 12, 14, 9, 31)
    b0 = _bar(t0, "4999.00", "5000.00", "4998.50", "4999.75")
    b1 = _bar(t0 + timedelta(minutes=1), "4999.75", "5002.00", "4999.75", "5001.75")
    # b2 creates a bullish FVG (low=5001.00 > b0.high=5000.00) AND is itself a Doji!
    b2 = _bar(t0 + timedelta(minutes=2), "5001.50", "5002.50", "5001.00", "5001.50")

    engine.on_bar(b0, bull)
    engine.on_bar(b1, bull)
    ev2 = engine.on_bar(b2, bull)
    assert ev2.signal is None
    assert len(engine.active_fvgs()) == 1


def test_fvg_expiration_and_invalidation() -> None:
    cfg = StrategyConfig(min_fvg_ticks=2, max_fvg_age_bars=2)
    engine = FVGDojiEngine(cfg, ContractConfig())
    any_regime = RegimeSnapshot(state=RegimeState.ANY)
    t0 = _et(2026, 12, 14, 9, 31)

    # Create bullish FVG at bar idx 2: [5000.00, 5001.00]
    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"), any_regime)
    assert len(engine.active_fvgs()) == 1

    # Invalidate bullish FVG when close < bottom (5000.00)
    engine.on_bar(_bar(t0 + timedelta(minutes=3), "5001.50", "5001.75", "4999.00", "4999.50"), any_regime)
    assert len(engine.active_fvgs()) == 0

    # Create bearish FVG and expire it via age > max_fvg_age_bars (2)
    engine.reset()
    engine.on_bar(_bar(t0, "5005.00", "5005.50", "5004.00", "5004.25"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "5004.25", "5004.25", "5002.00", "5002.25"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5002.25", "5003.00", "5001.50", "5001.75"), any_regime)
    assert len(engine.active_fvgs()) == 1  # created_idx = 2, [5003.00, 5004.00]

    # bar_idx 3 (age 1) and 4 (age 2) keep it alive; bar_idx 5 (age 3 > 2) expires it
    for step in range(3, 5):
        engine.on_bar(
            _bar(t0 + timedelta(minutes=step), "5001.75", "5002.25", "5001.50", "5002.00"),
            any_regime,
        )
    assert len(engine.active_fvgs()) == 1
    engine.on_bar(_bar(t0 + timedelta(minutes=5), "5001.75", "5002.25", "5001.50", "5002.00"), any_regime)
    assert len(engine.active_fvgs()) == 0


def test_session_gap_resets_three_candle_buffer() -> None:
    """Overnight/maintenance gap must NOT create an artificial cross-session FVG."""
    engine = FVGDojiEngine(StrategyConfig(ltf_minutes=1, min_fvg_ticks=2), ContractConfig())
    any_regime = RegimeSnapshot(state=RegimeState.ANY)

    t_close = _et(2026, 12, 14, 16, 58)
    engine.on_bar(_bar(t_close, "5000.00", "5000.50", "4999.50", "5000.25"), any_regime)
    engine.on_bar(_bar(t_close + timedelta(minutes=1), "5000.25", "5000.75", "5000.00", "5000.50"), any_regime)
    # 1-hour CME halt jump + huge gap up at 18:01
    t_reopen = _et(2026, 12, 14, 18, 1)
    engine.on_bar(_bar(t_reopen, "5010.00", "5011.00", "5009.50", "5010.75"), any_regime)
    assert len(engine.active_fvgs()) == 0


def test_conflicting_bull_and_bear_fvg_on_same_doji_is_skipped() -> None:
    logger = InMemoryEventLogger()
    engine = FVGDojiEngine(StrategyConfig(min_fvg_ticks=2, doji_body_ratio=0.15), ContractConfig(), logger=logger)
    any_regime = RegimeSnapshot(state=RegimeState.ANY)
    t0 = _et(2026, 12, 14, 10, 0)

    # Create Bullish FVG [5000.00, 5001.00]
    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5002.00", "4999.75", "5001.75"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.75", "5005.00", "5001.00", "5004.75"), any_regime)
    # Create Bearish FVG [5002.00, 5003.50] without invalidating Bullish FVG (close stays >= 5000.00)
    engine.on_bar(_bar(t0 + timedelta(minutes=3), "5004.50", "5004.75", "5003.50", "5003.75"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=4), "5003.75", "5003.75", "5001.50", "5001.75"), any_regime)
    engine.on_bar(_bar(t0 + timedelta(minutes=5), "5001.75", "5002.00", "5000.50", "5001.25"), any_regime)
    assert len(engine.active_fvgs()) == 2

    # Doji spanning 5000.50..5002.50 with close=5001.50 touches BOTH Bullish [5000,5001] and Bearish [5002,5003.5]
    doji = _bar(t0 + timedelta(minutes=6), "5001.50", "5002.50", "5000.50", "5001.50")
    ev = engine.on_bar(doji, any_regime)
    assert ev.signal is None
    assert any(
        e["reason"] == RejectionReason.CONFLICTING_FVG.value
        for e in logger.by_type("signal_rejected")
    )


def test_neutral_regime_suppresses_signal_without_deleting_fvg() -> None:
    engine = FVGDojiEngine(StrategyConfig(min_fvg_ticks=2), ContractConfig())
    neutral = RegimeSnapshot(state=RegimeState.NEUTRAL)
    t0 = _et(2026, 12, 14, 9, 31)

    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), neutral)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"), neutral)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"), neutral)
    assert len(engine.active_fvgs()) == 1

    doji = _bar(t0 + timedelta(minutes=3), "5001.25", "5002.50", "5000.50", "5001.50")
    ev = engine.on_bar(doji, neutral)
    assert ev.signal is None
    assert len(ev.rejected) == 1
    assert ev.rejected[0].reason == RejectionReason.REGIME_NEUTRAL
    # FVG must remain intact when suppressed by NEUTRAL
    assert len(engine.active_fvgs()) == 1


def test_stop_distance_bounds_rejection() -> None:
    cfg = StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=1, min_stop_ticks=10, max_stop_ticks=20)
    engine = FVGDojiEngine(cfg, ContractConfig())
    bull = RegimeSnapshot(state=RegimeState.BULLISH)
    t0 = _et(2026, 12, 14, 9, 31)

    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"), bull)

    # Tight stop: close=5000.50, sl=5000.00-0.25=4999.75 -> 3 ticks < min_stop_ticks=10
    doji = _bar(t0 + timedelta(minutes=3), "5000.50", "5001.25", "5000.25", "5000.50")
    ev = engine.on_bar(doji, bull)
    assert ev.signal is None
    assert len(ev.rejected) == 1
    assert ev.rejected[0].reason == RejectionReason.STOP_DISTANCE_BOUNDS


# ---------------------------------------------------------------------------
# 3. HTF/LTF Zero Lookahead & Heikin-Ashi Regime Isolation
# ---------------------------------------------------------------------------


def test_bar_aggregator_zero_lookahead_emission() -> None:
    agg = BarAggregator(ltf_minutes=1, htf_minutes=5, tz_name="America/New_York")
    base = _et(2026, 12, 14, 9, 31)

    # Minutes 09:31..09:34 are in-progress -> MUST return None
    for idx in range(4):
        b = _bar(
            base + timedelta(minutes=idx),
            f"{5000 + idx}.00",
            f"{5001 + idx}.00",
            f"{4999 + idx}.00",
            f"{5000 + idx}.50",
            vol=10,
        )
        assert agg.update(b) is None

    # Minute 09:35 completes the [09:30, 09:35] 5m bar -> emits with timestamp == 09:35 ET
    b5 = _bar(base + timedelta(minutes=4), "5004.00", "5006.00", "5003.50", "5005.75", vol=20)
    htf = agg.update(b5)
    assert htf is not None
    assert htf.timestamp == b5.timestamp
    assert htf.open == Decimal("5000.00")
    assert htf.high == Decimal("5006.00")
    assert htf.low == Decimal("4999.00")
    assert htf.close == Decimal("5005.75")
    assert htf.volume == 60


def test_heikin_ashi_warmup_pullback_tolerance_and_price_isolation() -> None:
    ha = HeikinAshiRegimeFilter(
        warmup_bars=5,
        confirm_bars=1,
        min_body_ratio=0.35,
        max_opposing_wick_ratio=0.25,
    )
    t0 = _et(2026, 12, 14, 8, 0)

    # First 4 HTF bars -> strictly NEUTRAL while warming up
    for i in range(4):
        px = 5000 + i * 2
        snap = ha.on_htf_bar(
            _bar(t0 + timedelta(minutes=5 * i), f"{px}.00", f"{px + 2}.50", f"{px}.00", f"{px + 2}.00")
        )
        assert snap.state == RegimeState.NEUTRAL
        assert not snap.warmed_up

    # 5th strong bullish HTF bar with small pullback lower wick -> BULLISH
    snap5 = ha.on_htf_bar(
        _bar(t0 + timedelta(minutes=20), "5008.00", "5012.00", "5007.50", "5011.50")
    )
    assert snap5.warmed_up
    assert snap5.state == RegimeState.BULLISH
    # Strict isolation: RegimeSnapshot has NO ha_open/ha_close/ha_high/ha_low attributes
    assert not hasattr(snap5, "ha_open")
    assert not hasattr(snap5, "ha_close")
    assert not hasattr(snap5, "ha_high")
    assert not hasattr(snap5, "ha_low")

    # Indecisive choppy bar with wide wicks on both sides -> NEUTRAL
    snap_chop = ha.on_htf_bar(
        _bar(t0 + timedelta(minutes=25), "5010.00", "5020.00", "5000.00", "5009.50")
    )
    assert snap_chop.state == RegimeState.NEUTRAL


def test_composite_ha_ema_regime_requires_agreement() -> None:
    ha = HeikinAshiRegimeFilter(warmup_bars=2, min_body_ratio=0.30, max_opposing_wick_ratio=0.30)
    ema = EmaRegimeFilter(period=2, timeframe="HTF")
    comp = CompositeRegimeFilter(ha_filter=ha, ema_filter=ema)

    t0 = _et(2026, 12, 14, 9, 0)
    comp.on_htf_bar(_bar(t0, "5000.00", "5003.00", "5000.00", "5002.50"))
    snap = comp.on_htf_bar(_bar(t0 + timedelta(minutes=5), "5002.50", "5006.00", "5002.50", "5005.50"))
    assert snap.state == RegimeState.BULLISH


# ---------------------------------------------------------------------------
# 4. PaperBroker Real-Time L1 Microstructure & Backtest SL-First Tie-Breaker
# ---------------------------------------------------------------------------


def test_paper_broker_realtime_l1_spread_latency_oco_and_conservative_tp() -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 10, 0, 0))
    broker = PaperBroker(
        contract_config=ContractConfig(
            tick_size=Decimal("0.25"),
            point_value=5.0,
            commission_per_side_usd=0.72,
            slippage_ticks=1,
        ),
        broker_config=BrokerConfig(simulated_latency_ms=100),
        clock=clock,
    )

    t0 = clock.now()
    broker.on_quote(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.25"), symbol="MESZ6"))

    order = BracketOrder(
        order_id="ORD-1",
        signal_id="SIG-1",
        symbol="MESZ6",
        side=Side.BUY,
        quantity=1,
        entry_price=Decimal("5000.25"),
        stop_loss=Decimal("4998.00"),
        take_profit=Decimal("5004.00"),
        submitted_at=t0,
    )
    broker.submit_bracket(order)

    # Quote arriving 50ms later (< 100ms latency) must NOT fill yet
    assert broker.on_quote(
        QuoteTick(timestamp=t0 + timedelta(milliseconds=50), bid=Decimal("5000.00"), ask=Decimal("5000.25"))
    ) == []
    assert len(broker.open_positions()) == 0

    # Quote arriving 100ms later fills Market BUY at ask (5000.25) + 1 tick slippage (0.25) = 5000.50
    fills = broker.on_quote(
        QuoteTick(timestamp=t0 + timedelta(milliseconds=100), bid=Decimal("5000.00"), ask=Decimal("5000.25"))
    )
    assert len(fills) == 1
    assert fills[0].fill_price == Decimal("5000.50")
    assert len(broker.open_positions()) == 1

    # Unrealized PnL marked to live bid (5000.00 - 5000.50 = -0.50 pts * $5 = -$2.50)
    assert broker.daily_unrealized_pnl_usd() == pytest.approx(-2.50)

    # Trade touching exact TP (5004.00) must NOT fill under conservative trade-through rule
    assert broker.on_trade(TradeTick(timestamp=t0 + timedelta(seconds=2), price=Decimal("5004.00"))) == []
    assert len(broker.open_positions()) == 1

    # Trade strictly through TP (5004.25 > 5004.00) fills TP at 5004.00 and closes position atomically
    tp_fills = broker.on_trade(TradeTick(timestamp=t0 + timedelta(seconds=3), price=Decimal("5004.25")))
    assert len(tp_fills) == 1
    assert tp_fills[0].exit_reason == ExitReason.TAKE_PROFIT
    assert tp_fills[0].fill_price == Decimal("5004.00")
    assert len(broker.open_positions()) == 0
    # Gross = (5004.00 - 5000.50) * $5 = $17.50; net = 17.50 - 2 * 0.72 = $16.06
    assert tp_fills[0].realized_pnl_usd == pytest.approx(16.06)
    # Paper account equity reflects opening balance ($10,000) + net realized PnL ($16.06)
    assert broker.starting_balance_usd == 10000.0
    assert broker.account_equity_usd() == pytest.approx(10016.06)
    assert broker.high_water_mark_usd == pytest.approx(10016.06)
    assert broker.drawdown_pct() == 0.0
    # After daily rollover, equity persists while daily PnL resets
    broker.reset_daily_stats()
    assert broker.daily_realized_pnl_usd() == 0.0
    assert broker.account_equity_usd() == pytest.approx(10016.06)


def test_paper_broker_bar_mode_worst_case_sl_first_tie_breaker() -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 10, 0))
    broker = PaperBroker(
        contract_config=ContractConfig(slippage_ticks=0, commission_per_side_usd=0.0),
        broker_config=BrokerConfig(simulated_latency_ms=0),
        clock=clock,
    )
    t0 = clock.now()
    broker.submit_bracket(
        BracketOrder(
            order_id="ORD-SL",
            signal_id="SIG-SL",
            symbol="MESZ6",
            side=Side.BUY,
            quantity=1,
            entry_price=Decimal("5000.00"),
            stop_loss=Decimal("4998.00"),
            take_profit=Decimal("5004.00"),
            submitted_at=t0,
        )
    )
    # Next bar opens at 5000.00, sweeps BOTH SL (4997.00) and TP (5005.00) -> SL MUST win
    bar_next = _bar(t0 + timedelta(minutes=1), "5000.00", "5005.00", "4997.00", "5004.50")
    fills = broker.on_bar(bar_next)
    assert len(fills) == 2
    assert fills[1].is_exit
    assert fills[1].exit_reason == ExitReason.STOP_LOSS
    assert broker.consecutive_losses() == 1


# ---------------------------------------------------------------------------
# 5. Live Safety Gate, Stale Feed Halt, Risk Guardrails & ET Log Rollover
# ---------------------------------------------------------------------------


def test_runtime_safety_gates_block_missing_schwab_creds_and_unconfirmed_live() -> None:
    # 1. Missing Schwab credentials rejected even in paper mode (no mock fallback)
    settings_no_creds = AppSettings(
        broker=BrokerConfig(execution_mode=ExecutionMode.PAPER),
        credentials=SchwabCredentials(SCHWAB_APP_KEY="", SCHWAB_APP_SECRET=""),
    )
    with pytest.raises(PermissionError, match="Missing Schwab credentials"):
        validate_runtime_safety(settings_no_creds)

    # 2. Live mode rejected without live_trading_confirmed=True
    settings_unconfirmed = AppSettings(
        broker=BrokerConfig(execution_mode=ExecutionMode.LIVE, live_trading_confirmed=False),
        credentials=SchwabCredentials(SCHWAB_APP_KEY="key123", SCHWAB_APP_SECRET="secret456"),
    )
    with pytest.raises(PermissionError, match="live_trading_confirmed"):
        validate_runtime_safety(settings_unconfirmed)

    # 3. Confirmed live + Schwab credentials passes
    settings_ok = settings_unconfirmed.model_copy(
        update={"broker": settings_unconfirmed.broker.model_copy(update={"live_trading_confirmed": True})}
    )
    validate_runtime_safety(settings_ok)

    # 4. Symantec VIP TOTP helper & HTML redaction work cleanly
    from schwab_auth import generate_vip_code, redact_html

    code = generate_vip_code("JBSWY3DPEHPK3PXP")
    assert len(code) == 6 and code.isdigit()
    with pytest.raises(ValueError, match="VIP_SECRET"):
        generate_vip_code("   ")

    redacted = redact_html('<input name="pw" value="supersecret" />{"access_token":"abc123"}')
    assert "supersecret" not in redacted
    assert "abc123" not in redacted
    assert "[REDACTED]" in redacted

    creds_auto = SchwabCredentials(
        SCHWAB_APP_KEY="k",
        SCHWAB_APP_SECRET="s",
        SCHWAB_USERNAME="u",
        SCHWAB_PASSWORD="p",
        VIP_SECRET="JBSWY3DPEHPK3PXP",
    )
    assert creds_auto.has_auto_auth_credentials() is True


def test_risk_manager_session_flatten_kill_switch_and_sizing() -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 10, 0))
    rm = RiskManager(
        risk_config=RiskConfig(
            sizing_mode=SizingMode.RISK_USD,
            risk_per_trade_usd=50.0,
            max_daily_loss_usd=100.0,
            max_consecutive_losses=2,
            max_concurrent_positions=1,
            session_start_et=time(9, 30),
            session_end_et=time(15, 45),
            auto_flatten_et=time(16, 45),
        ),
        contract_config=ContractConfig(tick_size=Decimal("0.25"), point_value=5.0),
        clock=clock,
    )
    assert rm.is_in_session(_et(2026, 12, 14, 9, 30))
    assert not rm.is_in_session(_et(2026, 12, 14, 9, 29))
    assert not rm.is_in_session(_et(2026, 12, 14, 15, 46))
    assert not rm.should_flatten(_et(2026, 12, 14, 16, 44))
    assert rm.should_flatten(_et(2026, 12, 14, 16, 45))
    assert not rm.should_flatten(_et(2026, 12, 14, 18, 0))

    # Build sample signal with 4-point stop ($20/contract on /MES -> floor(50/20) = 2 contracts)
    engine = FVGDojiEngine(StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=2), ContractConfig())
    bull = RegimeSnapshot(state=RegimeState.BULLISH)
    t0 = _et(2026, 12, 14, 10, 0)
    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"), bull)
    sig = engine.on_bar(_bar(t0 + timedelta(minutes=3), "5001.25", "5002.50", "5000.50", "5001.50"), bull).signal
    assert sig is not None  # risk = 2.00 pts = $10/contract -> floor(50/10) = 5 contracts

    qty, reason, _ = rm.evaluate_signal(sig, 0, 0.0, 0.0, 0, t0 + timedelta(minutes=3))
    assert reason is None and qty == 5

    # Kill-switch via consecutive losses
    qty_h, reason_h, _ = rm.evaluate_signal(sig, 0, -20.0, 0.0, 2, t0 + timedelta(minutes=3))
    assert qty_h == 0 and reason_h == RejectionReason.DAILY_KILL_SWITCH

    # Kill-switch via realized + unrealized daily loss
    qty_d, reason_d, _ = rm.evaluate_signal(sig, 0, -60.0, -45.0, 1, t0 + timedelta(minutes=3))
    assert qty_d == 0 and reason_d == RejectionReason.DAILY_KILL_SWITCH


def test_jsonl_logger_est_date_rollover_naming(tmp_path: Path) -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 23, 59))
    logger = JsonlEventLogger(
        config=LoggingConfig(
            log_dir=tmp_path / "logs",
            filename_prefix="trades",
            timezone="America/New_York",
            rollover_time_et=time(0, 0),
        ),
        clock=clock,
    )
    logger.log("fvg_created", {"fvg_id": "FVG-1"})
    clock.set(_et(2026, 12, 15, 0, 1))
    logger.log("fvg_created", {"fvg_id": "FVG-2"})
    logger.close()

    day1 = tmp_path / "logs" / "trades_2026-12-14.jsonl"
    day2 = tmp_path / "logs" / "trades_2026-12-15.jsonl"
    assert day1.exists() and day2.exists()
    assert json.loads(day1.read_text(encoding="utf-8").strip())["fvg_id"] == "FVG-1"
    assert json.loads(day2.read_text(encoding="utf-8").strip())["fvg_id"] == "FVG-2"

    # Also test CME 18:00 ET session trade-date rollover
    cme_clock = SimulatedClock(_et(2026, 12, 14, 17, 59))
    cme_logger = JsonlEventLogger(
        config=LoggingConfig(
            log_dir=tmp_path / "cme_logs",
            filename_prefix="trades",
            timezone="America/New_York",
            rollover_time_et=time(18, 0),
        ),
        clock=cme_clock,
    )
    cme_logger.log("pre_roll", {"n": 1})
    cme_clock.set(_et(2026, 12, 14, 18, 0))
    cme_logger.log("post_roll", {"n": 2})
    cme_logger.close()

    assert (tmp_path / "cme_logs" / "trades_2026-12-14.jsonl").exists()
    assert (tmp_path / "cme_logs" / "trades_2026-12-15.jsonl").exists()


# ---------------------------------------------------------------------------
# 6. Counterfactual Shadow-Trade Tracking, Persistence & Orchestrator Stale Halt
# ---------------------------------------------------------------------------


def test_counterfactual_tracking_and_parquet_persistence(tmp_path: Path) -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 10, 0))
    contract = ContractConfig(tick_size=Decimal("0.25"), point_value=5.0, commission_per_side_usd=0.72, slippage_ticks=1)
    store = FileCounterfactualStore(
        config=CounterfactualConfig(enabled=True, output_dir=tmp_path / "data", file_format="parquet"),
        clock=clock,
    )
    tracker = CounterfactualTracker(store=store, contract_config=contract, clock=clock)

    engine = FVGDojiEngine(StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=2, risk_reward=2.0), contract)
    neutral = RegimeSnapshot(state=RegimeState.NEUTRAL, ha_body_ratio=0.12, ha_lower_wick_ratio=0.45)

    t0 = _et(2026, 12, 14, 10, 0)
    engine.on_bar(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"), neutral)
    engine.on_bar(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"), neutral)
    engine.on_bar(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"), neutral)
    ev = engine.on_bar(_bar(t0 + timedelta(minutes=3), "5001.25", "5002.50", "5000.50", "5001.50"), neutral)
    assert len(ev.rejected) == 1
    tracker.record_rejection(ev.rejected[0])

    # Next bar fills at open (5001.50) + 1 tick slippage = 5001.75; reaches high 5006.00 >= TP (5005.50)
    b_next = _bar(t0 + timedelta(minutes=4), "5001.50", "5006.00", "5001.00", "5005.75")
    resolved = tracker.on_bar(b_next)
    assert len(resolved) == 1
    rec = resolved[0]
    assert rec.rejection_reason == RejectionReason.REGIME_NEUTRAL
    assert rec.exit_reason == ExitReason.TAKE_PROFIT
    assert rec.hypothetical_entry_price == Decimal("5001.75")
    assert rec.exit_price == Decimal("5005.50")
    assert rec.hypothetical_pnl_ticks == 15  # 3.75 pts / 0.25
    assert rec.ha_body_ratio == pytest.approx(0.12)

    out_path = tracker.flush()
    assert out_path is not None and out_path.exists()
    df = pd.read_parquet(out_path)
    assert len(df) == 1
    assert df.loc[0, "rejection_reason"] == "REGIME_NEUTRAL"


def test_orchestrator_halts_entry_when_feed_is_stale() -> None:
    clock = SimulatedClock(_et(2026, 12, 14, 10, 0))
    settings = AppSettings(
        contract=ContractConfig(),
        strategy=StrategyConfig(min_fvg_ticks=2),
        regime=RegimeConfig(mode=RegimeMode.NONE),
        broker=BrokerConfig(max_quote_staleness_sec=5.0, simulated_latency_ms=0),
    )
    logger = InMemoryEventLogger(clock=clock)
    store = InMemoryCounterfactualStore()
    broker = PaperBroker(settings.contract, settings.broker, clock, logger=logger)
    tracker = CounterfactualTracker(store, settings.contract, clock, logger=logger)
    orchestrator = TradingOrchestrator(
        settings=settings,
        feed=HistoricalFileDataFeed(Path("unused.csv")),
        aggregator=BarAggregator(1, 5),
        regime_filter=NullRegimeFilter(),
        strategy=FVGDojiEngine(settings.strategy, settings.contract, logger=logger),
        risk_manager=RiskManager(settings.risk, settings.contract, clock, logger=logger),
        broker=broker,
        counterfactual_tracker=tracker,
        clock=clock,
        logger=logger,
    )

    t0 = _et(2026, 12, 14, 10, 0)
    # Last live quote arrived at 10:00:00
    orchestrator.handle_event(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.25")))
    orchestrator.handle_event(_bar(t0, "4999.00", "5000.00", "4998.50", "4999.75"))
    orchestrator.handle_event(_bar(t0 + timedelta(minutes=1), "4999.75", "5001.50", "4999.75", "5001.25"))
    orchestrator.handle_event(_bar(t0 + timedelta(minutes=2), "5001.25", "5002.25", "5001.00", "5002.00"))

    # Clock is now 3 minutes past last live quote (> 5s staleness) -> must block entry!
    clock.set(t0 + timedelta(minutes=3))
    orchestrator.handle_event(_bar(t0 + timedelta(minutes=3), "5001.25", "5002.50", "5000.50", "5001.50"))
    assert len(broker.open_positions()) == 0
    assert any(e["reason"] == RejectionReason.STALE_FEED.value for e in logger.by_type("signal_rejected"))


# ---------------------------------------------------------------------------
# 7. TickBarBuilder & Backtester End-to-End A/B Regime Comparison
# ---------------------------------------------------------------------------


def test_tick_bar_builder_aggregates_websocket_trades_into_ltf_bars() -> None:
    builder = TickBarBuilder(ltf_minutes=1, symbol="MESZ6")
    t0 = _et(2026, 12, 14, 9, 30, 5)
    assert builder.update(TradeTick(timestamp=t0, price=Decimal("5000.00"), size=2)) is None
    assert builder.update(TradeTick(timestamp=t0 + timedelta(seconds=20), price=Decimal("5001.00"), size=3)) is None
    assert builder.update(TradeTick(timestamp=t0 + timedelta(seconds=40), price=Decimal("4999.50"), size=1)) is None

    # First tick in next minute (09:31:02) closes the 09:31 bar
    closed = builder.update(TradeTick(timestamp=_et(2026, 12, 14, 9, 31, 2), price=Decimal("5000.50"), size=4))
    assert closed is not None
    assert closed.timestamp == _et(2026, 12, 14, 9, 31, 0)
    assert closed.open == Decimal("5000.00")
    assert closed.high == Decimal("5001.00")
    assert closed.low == Decimal("4999.50")
    assert closed.close == Decimal("4999.50")
    assert closed.volume == 6


def test_backtester_end_to_end_and_ab_regime_sweep(tmp_path: Path) -> None:
    bars: list[Bar] = []
    # Seed 25 minutes of steady bullish 1m bars (5 closed 5m HTF bars) + FVG + Doji + TP rally
    t_start = _et(2026, 12, 14, 9, 31)
    price = Decimal("5000.00")
    for i in range(25):
        open_px = price
        high_px = price + Decimal("1.00")
        low_px = price
        close_px = price + Decimal("0.75")
        bars.append(
            _bar(
                t_start + timedelta(minutes=i),
                str(open_px),
                str(high_px),
                str(low_px),
                str(close_px),
            )
        )
        price = close_px

    # Construct an explicit Bullish FVG + Doji mitigation + TP hit
    t_fvg = t_start + timedelta(minutes=25)
    bars.append(_bar(t_fvg, str(price), str(price + Decimal("0.50")), str(price - Decimal("0.25")), str(price + Decimal("0.25"))))
    gap_bottom = price + Decimal("0.50")
    bars.append(_bar(t_fvg + timedelta(minutes=1), str(gap_bottom), str(gap_bottom + Decimal("2.00")), str(gap_bottom), str(gap_bottom + Decimal("1.75"))))
    gap_top = gap_bottom + Decimal("1.00")
    bars.append(_bar(t_fvg + timedelta(minutes=2), str(gap_top + Decimal("0.50")), str(gap_top + Decimal("1.50")), str(gap_top), str(gap_top + Decimal("1.25"))))
    # Doji mitigating FVG
    doji_close = gap_top + Decimal("0.50")
    bars.append(_bar(t_fvg + timedelta(minutes=3), str(doji_close - Decimal("0.25")), str(doji_close + Decimal("1.00")), str(gap_bottom + Decimal("0.25")), str(doji_close)))
    # Rally to hit TP cleanly
    bars.append(_bar(t_fvg + timedelta(minutes=4), str(doji_close), str(doji_close + Decimal("10.00")), str(doji_close), str(doji_close + Decimal("9.50"))))

    settings = AppSettings(
        contract=ContractConfig(),
        strategy=StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=2, risk_reward=2.0),
        regime=RegimeConfig(mode=RegimeMode.HTF_HA, htf_minutes=5, ha_warmup_bars=4, ema_filter_period=10),
        risk=RiskConfig(),
        counterfactual=CounterfactualConfig(enabled=True, output_dir=tmp_path / "data", file_format="csv"),
    )
    bt = build_backtester(settings)
    metrics = bt.run(bars, run_id="unit_test")
    assert metrics.total_trades >= 1
    assert metrics.trades_csv_path is not None and metrics.trades_csv_path.exists()

    ab_results = run_regime_ab_comparison(bars, settings, run_prefix="sweep")
    assert set(ab_results.keys()) == {
        RegimeMode.NONE,
        RegimeMode.EMA,
        RegimeMode.HTF_HA,
        RegimeMode.HTF_HA_EMA,
    }
    assert ab_results[RegimeMode.HTF_HA].total_trades >= 1


def test_default_workspace_config_toml_loads_cleanly() -> None:
    settings = load_settings(toml_path=Path("config.toml"), env_file=None)
    assert set(settings.contract.symbol.keys()).issubset({"MES", "ES", "MNQ", "NQ"})
    assert "NQ" in settings.contract.symbol
    assert settings.contract.resolve_contract_symbol(date(2026, 12, 15), symbol="NQ") == "/NQH27"
    assert settings.contract.tick_size_for("NQ") == Decimal("0.25")
    assert settings.contract.point_value_for("NQ") == 20.0
    assert settings.contract.exchange == "CME"
    assert settings.strategy.min_stop_ticks == 24
    assert settings.strategy.max_stop_ticks == 45
    assert settings.strategy.max_fvg_age_bars == 8
    assert settings.strategy.sl_buffer_ticks == 4
    assert settings.strategy.risk_reward == 1.5
    assert settings.strategy.require_directional_doji is True
    assert settings.contract.stop_bounds_for("NQ", 24, 45) == (24, 80)
    assert settings.contract.stop_bounds_for("ES", 24, 45) == (8, 32)
    assert settings.contract.fvg_bounds_for("NQ", 4, 40) == (6, 40)
    assert settings.contract.fvg_bounds_for("ES", 4, 40) == (4, 20)
    assert settings.risk.allow_24h_trading is False
    assert settings.exit.breakeven_trigger_r == 1.0
    assert settings.exit.breakeven_offset_ticks == 3
    assert settings.exit.trailing_activation_r == 1.25
    assert settings.exit.trailing_distance_ticks == 12
    assert settings.regime.mode == RegimeMode.EMA
    assert settings.broker.provider == "schwab"
    assert settings.broker.execution_mode == ExecutionMode.PAPER
    assert settings.broker.live_trading_confirmed is False
    assert settings.logging.log_dir == Path("logs")
    assert settings.counterfactual.output_dir == Path("data")


def test_bearish_fvg_short_directional_rounding_and_historical_feed_parquet(tmp_path: Path) -> None:
    cfg = StrategyConfig(min_fvg_ticks=2, sl_buffer_ticks=2, risk_reward=2.0, min_stop_ticks=4, max_stop_ticks=40)
    engine = FVGDojiEngine(cfg, ContractConfig(tick_size=Decimal("0.25")))
    bear = RegimeSnapshot(state=RegimeState.BEARISH)
    t0 = _et(2026, 12, 14, 10, 0)

    # Bearish FVG: b0.low = 5010.00, b2.high = 5008.75 -> gap = 1.25 (5 ticks >= 2)
    b0 = _bar(t0, "5011.00", "5011.50", "5010.00", "5010.25")
    b1 = _bar(t0 + timedelta(minutes=1), "5010.25", "5010.25", "5008.00", "5008.25")
    b2 = _bar(t0 + timedelta(minutes=2), "5008.25", "5008.75", "5007.50", "5007.75")
    # Bearish Doji mitigating [5008.75, 5010.00]: high=5009.50 >= 5008.75, close=5008.50 <= 5010.00
    b3 = _bar(t0 + timedelta(minutes=3), "5008.75", "5009.50", "5007.50", "5008.50")

    engine.on_bar(b0, bear)
    engine.on_bar(b1, bear)
    engine.on_bar(b2, bear)
    ev3 = engine.on_bar(b3, bear)
    assert ev3.signal is not None
    sig = ev3.signal
    assert sig.side == Side.SELL
    # SL = ceil(max(5009.50, 5010.00) + 2*0.25) = 5010.50 -> risk = 2.00 (8 ticks)
    assert sig.stop_loss == Decimal("5010.50")
    assert sig.stop_distance_ticks == 8
    # TP = ceil(5008.50 - 2.00 * 2.0) = 5004.50
    assert sig.take_profit == Decimal("5004.50")

    # Verify HistoricalFileDataFeed round-trips Parquet with exact Decimal prices
    pq_path = tmp_path / "bars.parquet"
    pd.DataFrame(
        [
            {
                "timestamp": b.timestamp.isoformat(),
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": b.volume,
            }
            for b in (b0, b1, b2, b3)
        ]
    ).to_parquet(pq_path, index=False)

    loaded = HistoricalFileDataFeed(pq_path, symbol="MESZ6").load_bars()
    assert len(loaded) == 4
    assert loaded[0].low == Decimal("5010.0")
    assert loaded[2].high == Decimal("5008.75")


def test_dynamic_exits_breakeven_trailing_stop_regime_flip_and_daily_loss_flatten() -> None:
    # 1. Breakeven + Trailing Stop ratchet on live quotes (never widens, exits with TRAILING_STOP)
    clock = SimulatedClock(_et(2026, 12, 15, 10, 0))
    contract = ContractConfig(tick_size=Decimal("0.25"), point_value=5.0, slippage_ticks=0, commission_per_side_usd=0.0)
    exit_cfg = ExitConfig(
        breakeven_enabled=True,
        breakeven_trigger_r=1.0,
        breakeven_offset_ticks=1,
        trailing_stop_enabled=True,
        trailing_activation_r=1.5,
        trailing_distance_ticks=4,  # 1.00 pt trail
    )
    broker = PaperBroker(contract, BrokerConfig(simulated_latency_ms=0), clock, exit_config=exit_cfg)
    t0 = clock.now()
    broker.on_quote(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    broker.submit_bracket(
        BracketOrder(
            order_id="ORD-DYN",
            signal_id="SIG-DYN",
            symbol="/MESH27",
            side=Side.BUY,
            quantity=1,
            entry_price=Decimal("5000.00"),
            stop_loss=Decimal("4998.00"),  # initial 1R = 2.00 pts
            take_profit=Decimal("5010.00"),
            submitted_at=t0,
        )
    )
    # Fill entry at 5000.00
    broker.on_quote(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    assert len(broker.open_positions()) == 1

    # Price rallies to +1.0R (5002.00) -> Breakeven arms at 5000.25 (+1 tick)
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(seconds=5), bid=Decimal("5002.00"), ask=Decimal("5002.25"), symbol="/MESH27"))
    pos = broker.open_positions()[0]
    assert pos.breakeven_armed is True
    assert pos.trailing_armed is False
    assert pos.stop_loss == Decimal("5000.25")

    # Price rallies to +2.0R (5004.00) -> Trailing stop activates & ratchets SL to 5003.00 (4 ticks behind)
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(seconds=10), bid=Decimal("5004.00"), ask=Decimal("5004.25"), symbol="/MESH27"))
    pos = broker.open_positions()[0]
    assert pos.trailing_armed is True
    assert pos.stop_loss == Decimal("5003.00")

    # Pullback to 5003.50 must NOT widen trailing SL
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(seconds=15), bid=Decimal("5003.50"), ask=Decimal("5003.75"), symbol="/MESH27"))
    assert broker.open_positions()[0].stop_loss == Decimal("5003.00")

    # Drop to 5003.00 triggers TRAILING_STOP with locked profit
    exit_fills = broker.on_quote(QuoteTick(timestamp=t0 + timedelta(seconds=20), bid=Decimal("5003.00"), ask=Decimal("5003.25"), symbol="/MESH27"))
    assert len(exit_fills) == 1
    assert exit_fills[0].exit_reason == ExitReason.TRAILING_STOP
    assert exit_fills[0].realized_pnl_usd == pytest.approx(15.0)

    # 2. Hard Daily-Loss Auto-Liquidation & HTF Regime Flip Exit in TradingOrchestrator
    settings = AppSettings(
        contract=ContractConfig(tick_size=Decimal("0.25"), point_value=5.0, slippage_ticks=0, commission_per_side_usd=0.0),
        risk=RiskConfig(max_daily_loss_usd=50.0),
        exit=ExitConfig(
            breakeven_enabled=False,
            trailing_stop_enabled=False,
            exit_on_regime_flip=True,
            hard_daily_loss_flatten=True,
        ),
        broker=BrokerConfig(simulated_latency_ms=0),
    )
    logger = InMemoryEventLogger(clock=clock)
    broker2 = PaperBroker(settings.contract, settings.broker, clock, logger=logger, exit_config=settings.exit)

    class _SwitchableRegime:
        def __init__(self) -> None:
            self.state = RegimeState.BULLISH

        def on_ltf_bar(self, bar: Bar) -> RegimeSnapshot:
            return RegimeSnapshot(state=self.state, timestamp=bar.timestamp, warmed_up=True)

        def on_htf_bar(self, bar: Bar) -> RegimeSnapshot:
            return RegimeSnapshot(state=self.state, timestamp=bar.timestamp, warmed_up=True)

        def current_snapshot(self) -> RegimeSnapshot:
            return RegimeSnapshot(state=self.state, warmed_up=True)

        def reset(self) -> None:
            pass

    reg = _SwitchableRegime()
    orch = TradingOrchestrator(
        settings=settings,
        feed=HistoricalFileDataFeed(Path("unused.csv")),
        aggregator=BarAggregator(1, 5),
        regime_filter=reg,
        strategy=FVGDojiEngine(settings.strategy, settings.contract, logger=logger),
        risk_manager=RiskManager(settings.risk, settings.contract, clock, logger=logger),
        broker=broker2,
        counterfactual_tracker=CounterfactualTracker(InMemoryCounterfactualStore(), settings.contract, clock),
        clock=clock,
        logger=logger,
    )

    # Open a long position at 5000.00 (wide SL at 4980.00)
    broker2.on_quote(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    broker2.submit_bracket(
        BracketOrder(
            order_id="ORD-FLIP",
            signal_id="SIG-FLIP",
            symbol="/MESH27",
            side=Side.BUY,
            quantity=1,
            entry_price=Decimal("5000.00"),
            stop_loss=Decimal("4980.00"),
            take_profit=Decimal("5020.00"),
            submitted_at=t0,
        )
    )
    broker2.on_quote(QuoteTick(timestamp=t0, bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    assert len(broker2.open_positions()) == 1

    # Flip HTF regime to BEARISH -> next bar close exits with REGIME_FLIP
    reg.state = RegimeState.BEARISH
    orch.handle_event(_bar(t0 + timedelta(minutes=1), "5000.00", "5001.00", "4999.00", "4999.50", symbol="/MESH27"))
    assert len(broker2.open_positions()) == 0
    assert broker2.fills[-1].exit_reason == ExitReason.REGIME_FLIP

    # Open a second long and drop live bid by 12 pts (-$60 <= -$50 max_daily_loss_usd) -> DAILY_LOSS_KILL
    reg.state = RegimeState.BULLISH
    broker2.reset_daily_stats()
    broker2.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    broker2.submit_bracket(
        BracketOrder(
            order_id="ORD-KILL",
            signal_id="SIG-KILL",
            symbol="/MESH27",
            side=Side.BUY,
            quantity=1,
            entry_price=Decimal("5000.00"),
            stop_loss=Decimal("4970.00"),
            take_profit=Decimal("5020.00"),
            submitted_at=t0 + timedelta(minutes=2),
        )
    )
    broker2.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("5000.00"), ask=Decimal("5000.00"), symbol="/MESH27"))
    assert len(broker2.open_positions()) == 1

    orch.handle_event(QuoteTick(timestamp=t0 + timedelta(minutes=3), bid=Decimal("4988.00"), ask=Decimal("4988.25"), symbol="/MESH27"))
    assert len(broker2.open_positions()) == 0
    assert broker2.fills[-1].exit_reason == ExitReason.DAILY_LOSS_KILL


def test_risk_manager_24h_trading_and_concurrency_cap() -> None:
    """allow_24h_trading permits Globex overnight entries, pauses at CME halt, and enforces concurrency."""
    cfg = RiskConfig(allow_24h_trading=True, max_concurrent_positions=10, risk_per_trade_usd=100.0)
    contract = ContractConfig()
    clock = SimulatedClock(_et(2026, 12, 15, 1, 45))
    rm = RiskManager(cfg, contract, clock)

    # Overnight Globex (01:45 ET) and evening reopen (18:05 ET) are allowed
    assert rm.is_in_session(_et(2026, 12, 15, 1, 45)) is True
    assert rm.is_in_session(_et(2026, 12, 15, 18, 5)) is True
    assert rm.is_in_session(_et(2026, 12, 15, 16, 44)) is True

    # Pre-halt / CME maintenance window [16:45, 18:00) is paused
    assert rm.is_in_session(_et(2026, 12, 15, 16, 45)) is False
    assert rm.is_in_session(_et(2026, 12, 15, 17, 30)) is False

    sig = TradeSignal(
        signal_id="SIG-24H",
        timestamp=_et(2026, 12, 15, 1, 45),
        symbol="/MESH27",
        side=Side.BUY,
        signal_price=Decimal("7105.00"),
        stop_loss=Decimal("7103.00"),
        take_profit=Decimal("7109.00"),
        stop_distance_ticks=8,
        fvg_id="FVG-1",
        fvg_bottom=Decimal("7103.50"),
        fvg_top=Decimal("7105.50"),
        fvg_age_bars=3,
        doji_body_ratio=0.1,
        regime_snapshot=RegimeSnapshot(state=RegimeState.BULLISH),
    )

    # 9 open positions allowed (< 10)
    qty, reason, _ = rm.evaluate_signal(sig, open_positions=9, daily_realized_pnl_usd=0.0, daily_unrealized_pnl_usd=0.0, consecutive_losses=0, now=_et(2026, 12, 15, 1, 45))
    assert reason is None
    assert qty > 0

    # 10 open positions blocked (== 10)
    qty2, reason2, _ = rm.evaluate_signal(sig, open_positions=10, daily_realized_pnl_usd=0.0, daily_unrealized_pnl_usd=0.0, consecutive_losses=0, now=_et(2026, 12, 15, 1, 45))
    assert qty2 == 0
    assert reason2 == RejectionReason.MAX_CONCURRENT_POSITIONS


def test_multi_symbol_orchestrator_detects_fvgs_and_isolates_broker_across_all_symbols() -> None:
    """All symbols in [contract.symbol] get independent FVG detection, regime tracking, sizing, and broker isolation."""
    settings = AppSettings(
        contract=ContractConfig(),
        strategy=StrategyConfig(min_fvg_ticks=2, doji_body_ratio=0.15, sl_buffer_ticks=2),
        regime=RegimeConfig(mode=RegimeMode.NONE),
        risk=RiskConfig(allow_24h_trading=True, max_concurrent_positions=10, risk_per_trade_usd=100.0),
        broker=BrokerConfig(simulated_latency_ms=0),
    )
    t0 = _et(2026, 12, 15, 10, 0)
    clock = SimulatedClock(t0)
    logger = InMemoryEventLogger(clock=clock)
    broker = PaperBroker(settings.contract, settings.broker, clock, logger=logger, exit_config=settings.exit)
    rm = RiskManager(settings.risk, settings.contract, clock, logger=logger)
    cf = CounterfactualTracker(InMemoryCounterfactualStore(), settings.contract, clock)

    aggregators = {r: BarAggregator(1, 5) for r in settings.contract.symbol}
    regime_filters = {r: NullRegimeFilter() for r in settings.contract.symbol}
    strategies = {r: FVGDojiEngine(settings.strategy, settings.contract, logger=logger, symbol=r) for r in settings.contract.symbol}

    class _DummyFeed:
        async def connect(self) -> None: ...
        async def disconnect(self) -> None: ...
        async def fetch_warmup_bars(self, count: int) -> list[Bar]:
            return []
        async def stream(self):  # type: ignore[no-untyped-def]
            if False:
                yield None

    orch = TradingOrchestrator(
        settings=settings,
        feed=_DummyFeed(),
        aggregator=aggregators["MES"],
        regime_filter=regime_filters["MES"],
        strategy=strategies["MES"],
        risk_manager=rm,
        broker=broker,
        counterfactual_tracker=cf,
        clock=clock,
        logger=logger,
        aggregators=aggregators,
        regime_filters=regime_filters,
        strategies=strategies,
    )

    # Create Bullish FVG on BOTH /MESH27 (~7100) and /MNQH27 (~26400) simultaneously
    orch.handle_event(_bar(t0, "7100.00", "7101.00", "7099.50", "7100.75", symbol="/MESH27"))
    orch.handle_event(_bar(t0, "26400.00", "26402.00", "26399.00", "26401.50", symbol="/MNQH27"))

    orch.handle_event(_bar(t0 + timedelta(minutes=1), "7100.75", "7103.00", "7100.75", "7102.75", symbol="/MESH27"))
    orch.handle_event(_bar(t0 + timedelta(minutes=1), "26401.50", "26408.00", "26401.50", "26407.50", symbol="/MNQH27"))

    orch.handle_event(_bar(t0 + timedelta(minutes=2), "7102.75", "7104.00", "7102.25", "7103.50", symbol="/MESH27"))
    orch.handle_event(_bar(t0 + timedelta(minutes=2), "26407.50", "26410.00", "26405.00", "26409.00", symbol="/MNQH27"))

    assert len(orch.active_fvgs_for("MES")) == 1
    assert len(orch.active_fvgs_for("MNQ")) == 1
    assert len(orch.active_fvgs_for("ES")) == 0
    assert len(orch.all_active_fvgs()) == 2

    # Open positions on BOTH /MESH27 and /MNQH27 and verify quotes on MNQ do NOT affect MES
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("7103.50"), ask=Decimal("7103.75"), symbol="/MESH27"))
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("26409.00"), ask=Decimal("26409.25"), symbol="/MNQH27"))

    # Verify RiskManager uses per-symbol point_value (MES=$5/pt -> 10 qty for 2pt stop; MNQ=$2/pt -> 25 qty for 2pt stop)
    mes_sig = TradeSignal(
        signal_id="S-MES", timestamp=t0, symbol="/MESH27", side=Side.BUY,
        signal_price=Decimal("7103.50"), stop_loss=Decimal("7101.50"), take_profit=Decimal("7107.50"),
        stop_distance_ticks=8, fvg_id="F1", fvg_bottom=Decimal("7101.00"), fvg_top=Decimal("7102.25"),
        fvg_age_bars=1, doji_body_ratio=0.1, regime_snapshot=RegimeSnapshot(state=RegimeState.ANY),
    )
    mnq_sig = TradeSignal(
        signal_id="S-MNQ", timestamp=t0, symbol="/MNQH27", side=Side.BUY,
        signal_price=Decimal("26409.00"), stop_loss=Decimal("26407.00"), take_profit=Decimal("26413.00"),
        stop_distance_ticks=8, fvg_id="F1", fvg_bottom=Decimal("26402.00"), fvg_top=Decimal("26405.00"),
        fvg_age_bars=1, doji_body_ratio=0.1, regime_snapshot=RegimeSnapshot(state=RegimeState.ANY),
    )
    assert rm.compute_contract_size(mes_sig) == 10
    assert rm.compute_contract_size(mnq_sig) == 25

    broker.submit_bracket(BracketOrder("ORD-MES", "S-MES", "/MESH27", Side.BUY, 1, Decimal("7103.50"), Decimal("7101.50"), Decimal("7107.50"), t0 + timedelta(minutes=2)))
    broker.submit_bracket(BracketOrder("ORD-MNQ", "S-MNQ", "/MNQH27", Side.BUY, 1, Decimal("26409.00"), Decimal("26407.00"), Decimal("26413.00"), t0 + timedelta(minutes=2)))
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("7103.50"), ask=Decimal("7103.75"), symbol="/MESH27"))
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=2), bid=Decimal("26409.00"), ask=Decimal("26409.25"), symbol="/MNQH27"))
    assert len(broker.open_positions()) == 2

    # High quote on MNQ must NOT trigger TP on MES (7107.50)
    broker.on_quote(QuoteTick(timestamp=t0 + timedelta(minutes=3), bid=Decimal("26410.00"), ask=Decimal("26410.25"), symbol="/MNQH27"))
    assert len(broker.open_positions()) == 2

    # Closing MNQ positions only must leave MES position open
    broker.close_positions_for_symbol("MNQ", t0 + timedelta(minutes=4), ExitReason.REGIME_FLIP)
    remaining = broker.open_positions()
    assert len(remaining) == 1
    assert remaining[0].symbol == "/MESH27"


def test_live_entry_drift_guard_and_live_risk_cap() -> None:
    """Reject stale-bar chases > max_entry_drift_ticks, cap live qty risk, and cancel latency-gapped orders."""
    t0 = _et(2026, 12, 15, 10, 0)
    clock = SimulatedClock(t0)
    settings = AppSettings(
        contract=ContractConfig(active_symbol="NQ", slippage_ticks=1),
        strategy=StrategyConfig(min_fvg_ticks=2, doji_body_ratio=0.15, sl_buffer_ticks=2, min_stop_ticks=4, max_stop_ticks=45),
        regime=RegimeConfig(mode=RegimeMode.NONE),
        risk=RiskConfig(allow_24h_trading=True, max_concurrent_positions=10, risk_per_trade_usd=1000.0),
        broker=BrokerConfig(simulated_latency_ms=50, max_entry_drift_ticks=6, max_quote_staleness_sec=60.0),
    )
    logger = InMemoryEventLogger(clock=clock)
    store = InMemoryCounterfactualStore()
    broker = PaperBroker(settings.contract, settings.broker, clock, logger=logger, exit_config=settings.exit)
    tracker = CounterfactualTracker(store, settings.contract, clock, logger=logger)
    rm = RiskManager(settings.risk, settings.contract, clock, logger=logger)

    class _DummyFeed:
        async def connect(self) -> None: ...
        async def disconnect(self) -> None: ...
        async def fetch_warmup_bars(self, count: int) -> list[Bar]:
            return []
        async def stream(self):  # type: ignore[no-untyped-def]
            if False:
                yield None

    orch = TradingOrchestrator(
        settings=settings,
        feed=_DummyFeed(),
        aggregator=BarAggregator(1, 5),
        regime_filter=NullRegimeFilter(),
        strategy=FVGDojiEngine(settings.strategy, settings.contract, logger=logger, symbol="NQ"),
        risk_manager=rm,
        broker=broker,
        counterfactual_tracker=tracker,
        clock=clock,
        logger=logger,
    )

    # 1. Build Bullish FVG [26500.00, 26502.00] on /NQH27
    orch.handle_event(_bar(t0, "26498.00", "26500.00", "26497.00", "26499.50", symbol="/NQH27"))
    orch.handle_event(_bar(t0 + timedelta(minutes=1), "26499.50", "26504.00", "26499.50", "26503.50", symbol="/NQH27"))
    orch.handle_event(_bar(t0 + timedelta(minutes=2), "26503.50", "26506.00", "26502.00", "26505.00", symbol="/NQH27"))

    # Live quote has already jumped +12 pts (+48 ticks > max 6t) before delayed Doji bar arrives
    clock.set(t0 + timedelta(minutes=3))
    orch.handle_event(QuoteTick(timestamp=t0 + timedelta(minutes=3), bid=Decimal("26514.00"), ask=Decimal("26514.25"), symbol="/NQH27"))
    # Doji closes at 26502.25 mitigating FVG [26500, 26502], SL = 26499.50
    orch.handle_event(_bar(t0 + timedelta(minutes=3), "26502.25", "26504.00", "26501.00", "26502.25", symbol="/NQH27"))
    assert len(broker.open_positions()) == 0
    assert any(e["reason"] == RejectionReason.ENTRY_DRIFT_EXCEEDED.value for e in logger.by_type("signal_rejected"))

    # 2. Build a second Bullish FVG and test small adverse drift (4t <= 6t) trims qty so live risk <= $1000
    t2 = t0 + timedelta(minutes=10)
    clock.set(t2)
    orch.handle_event(_bar(t2, "26510.00", "26512.00", "26509.00", "26511.50", symbol="/NQH27"))
    orch.handle_event(_bar(t2 + timedelta(minutes=1), "26511.50", "26516.00", "26511.50", "26515.50", symbol="/NQH27"))
    orch.handle_event(_bar(t2 + timedelta(minutes=2), "26515.50", "26518.00", "26514.00", "26517.00", symbol="/NQH27"))
    # Live ask is 26515.50 (+4t above Doji close 26514.50). SL = 26511.50 -> signal risk = 3.0pt ($60/ct -> 16ct),
    # but effective live fill = 26515.50 + 0.25 slip = 26515.75 -> live risk = 4.25pt ($85/ct -> 11ct <= $1000!)
    clock.set(t2 + timedelta(minutes=3))
    orch.handle_event(QuoteTick(timestamp=t2 + timedelta(minutes=3), bid=Decimal("26515.25"), ask=Decimal("26515.50"), symbol="/NQH27"))
    orch.handle_event(_bar(t2 + timedelta(minutes=3), "26514.50", "26516.00", "26513.00", "26514.50", symbol="/NQH27"))
    # Quote arrives after 50ms latency -> fills with capped qty=11 (live stop risk 11 * $85 = $935 <= $1000)
    orch.handle_event(QuoteTick(timestamp=t2 + timedelta(minutes=3, milliseconds=60), bid=Decimal("26515.25"), ask=Decimal("26515.50"), symbol="/NQH27"))
    assert len(broker.open_positions()) == 1
    pos = broker.open_positions()[0]
    assert pos.quantity == 11
    live_risk_usd = float(pos.entry_price - pos.stop_loss) * 20.0 * pos.quantity
    assert live_risk_usd <= 1000.0

    # 3. Execution-time guard: pending order whose quote gaps > 6t during 50ms latency is cancelled
    broker.flatten_all(t2 + timedelta(minutes=4), ExitReason.MANUAL)
    broker.submit_bracket(
        BracketOrder(
            order_id="ORD-GAP",
            signal_id="SIG-GAP",
            symbol="/NQH27",
            side=Side.BUY,
            quantity=5,
            entry_price=Decimal("26520.00"),
            stop_loss=Decimal("26510.00"),
            take_profit=Decimal("26540.00"),
            submitted_at=t2 + timedelta(minutes=5),
        )
    )
    broker.on_quote(
        QuoteTick(
            timestamp=t2 + timedelta(minutes=5, milliseconds=100),
            bid=Decimal("26524.75"),
            ask=Decimal("26525.00"),  # +20t drift > 6t
            symbol="/NQH27",
        )
    )
    assert len(broker.open_positions()) == 0
    assert len(logger.by_type("order_rejected_drift")) == 1


@pytest.mark.asyncio
async def test_schwab_feed_auto_reconnects_on_stale_stream_and_throttles_warnings() -> None:
    """When Schwab WS stalls or disconnects, feed logs stale once and auto-reconnects + re-subscribes."""
    t0 = _et(2026, 12, 15, 21, 5)  # Active Globex evening (not CME halt)
    clock = SimulatedClock(t0)
    logger = InMemoryEventLogger(clock=clock)

    class _FakeStream:
        def __init__(self) -> None:
            self.active = True
            self.starts = 0
            self.stops = 0
            self.sent: list[dict[str, object]] = []
            self._receiver = None

        def start(self, receiver=None) -> None:  # type: ignore[no-untyped-def]
            self.starts += 1
            self.active = True
            self._receiver = receiver
            # On the 2nd start (reconnect), emit a live quote to confirm recovery
            if self.starts == 2 and receiver is not None:
                msg = json.dumps(
                    {
                        "data": [
                            {
                                "service": "LEVELONE_FUTURES",
                                "timestamp": int(t0.timestamp() * 1000),
                                "content": [{"key": "/NQH27", "1": 25900.0, "2": 25900.5}],
                            }
                        ]
                    }
                )
                receiver(msg)

        def stop(self) -> None:
            self.stops += 1
            self.active = False

        def level_one_futures(self, syms, fields, command="SUBS"):  # type: ignore[no-untyped-def]
            return {"service": "LEVELONE_FUTURES", "syms": list(syms), "command": command}

        def chart_futures(self, syms, fields, command="SUBS"):  # type: ignore[no-untyped-def]
            return {"service": "CHART_FUTURES", "syms": list(syms), "command": command}

        def send(self, req) -> None:  # type: ignore[no-untyped-def]
            self.sent.append(req)

    fake_stream = _FakeStream()
    feed = SchwabMarketDataFeed(
        schwab_client=object(),
        contract_config=ContractConfig(active_symbol="NQ"),
        strategy_config=StrategyConfig(),
        broker_config=BrokerConfig(max_quote_staleness_sec=0.05, reconnect_backoff_sec=0.01),
        clock=clock,
        logger=logger,
        schwab_stream=fake_stream,
    )
    await feed.connect()
    assert fake_stream.starts == 1

    # Simulate silent WebSocket drop (stream.active -> False)
    fake_stream.active = False

    got_events = []
    async for ev in feed.stream():
        got_events.append(ev)
        await feed.disconnect()
        break

    assert len(got_events) == 1
    assert isinstance(got_events[0], QuoteTick)
    assert got_events[0].symbol == "/NQH27"
    assert fake_stream.starts == 2
    assert len(logger.by_type("feed_reconnected")) == 1
    assert len(logger.by_type("feed_stale_warning")) == 1


def test_chart_futures_emits_closed_bar_immediately_without_60s_lag_and_deduplicates() -> None:
    """When Schwab delivers a completed 1m CHART_FUTURES candle (section_ts >= bar_close_ts),
    SchwabMarketDataFeed must emit it immediately rather than waiting 60s for the next candle.
    """
    t0 = _et(2026, 12, 16, 10, 31, 0)
    clock = SimulatedClock(t0)
    feed = SchwabMarketDataFeed(
        schwab_client=object(),
        contract_config=ContractConfig(active_symbol="NQ"),
        strategy_config=StrategyConfig(ltf_minutes=1),
        broker_config=BrokerConfig(),
        clock=clock,
    )

    m1_open_ms = int(_et(2026, 12, 16, 10, 31, 0).timestamp() * 1000)
    # Schwab delivers the completed 10:31-10:32 bar at 10:32:03 (section_ts >= bar_close_ts)
    m1_delivered_ms = int(_et(2026, 12, 16, 10, 32, 3).timestamp() * 1000)
    frame = {
        "data": [
            {
                "service": "CHART_FUTURES",
                "timestamp": m1_delivered_ms,
                "content": [
                    {
                        "key": "/NQH27",
                        "1": m1_open_ms,
                        "2": 28000.0,
                        "3": 28005.0,
                        "4": 27998.0,
                        "5": 28002.5,
                        "6": 420,
                    }
                ],
            }
        ]
    }
    emitted = feed.parse_message(frame)
    assert len(emitted) == 1
    assert isinstance(emitted[0], Bar)
    assert emitted[0].timestamp == _et(2026, 12, 16, 10, 32, 0)
    assert emitted[0].close == Decimal("28002.5")

    # Duplicate delivery for the same minute must be ignored
    assert feed.parse_message(frame) == []


def test_chart_futures_rolls_up_1m_candles_to_configured_ltf_minutes() -> None:
    """When strategy.ltf_minutes=5, 1m CHART_FUTURES candles must aggregate into clock-aligned 5m bars."""
    clock = SimulatedClock(_et(2026, 12, 22, 10, 0, 0))
    feed = SchwabMarketDataFeed(
        schwab_client=object(),
        contract_config=ContractConfig(active_symbol="NQ"),
        strategy_config=StrategyConfig(ltf_minutes=5),
        broker_config=BrokerConfig(),
        clock=clock,
    )

    def _chart_frame(minute: int, o: float, h: float, low_px: float, c: float, vol: int) -> dict[str, object]:
        open_dt = _et(2026, 12, 22, 10, minute, 0)
        delivered_dt = open_dt + timedelta(minutes=1, seconds=3)
        return {
            "data": [
                {
                    "service": "CHART_FUTURES",
                    "timestamp": int(delivered_dt.timestamp() * 1000),
                    "content": [
                        {
                            "key": "/NQH27",
                            "1": int(open_dt.timestamp() * 1000),
                            "2": o,
                            "3": h,
                            "4": low_px,
                            "5": c,
                            "6": vol,
                        }
                    ],
                }
            ]
        }

    # Minutes 0..3 accumulate silently without premature emission
    assert feed.parse_message(_chart_frame(0, 28000.0, 28004.0, 27999.0, 28002.0, 100)) == []
    assert feed.parse_message(_chart_frame(1, 28002.0, 28010.0, 28001.0, 28008.0, 120)) == []
    assert feed.parse_message(_chart_frame(2, 28008.0, 28009.0, 27995.0, 27997.0, 150)) == []
    assert feed.parse_message(_chart_frame(3, 27997.0, 28003.0, 27996.0, 28001.0, 110)) == []

    # Minute 4 (10:04-10:05) completes the 5m bar immediately on close
    events = feed.parse_message(_chart_frame(4, 28001.0, 28006.0, 28000.0, 28005.5, 140))
    assert len(events) == 1
    bar_5m = events[0]
    assert isinstance(bar_5m, Bar)
    assert bar_5m.timestamp == _et(2026, 12, 22, 10, 5, 0)
    assert bar_5m.open == Decimal("28000.0")
    assert bar_5m.high == Decimal("28010.0")
    assert bar_5m.low == Decimal("27995.0")
    assert bar_5m.close == Decimal("28005.5")
    assert bar_5m.volume == 620


def test_per_symbol_stop_distance_bounds_override_strategy_defaults() -> None:
    """ES with min_stop_ticks=8 accepts a 12-tick stop while NQ with min_stop_ticks=24 rejects it."""
    contract = ContractConfig(
        symbol={
            "NQ": {"tick_size": Decimal("0.25"), "point_value": 20.0, "exchange": "CME", "min_stop_ticks": 24, "max_stop_ticks": 80},
            "ES": {"tick_size": Decimal("0.25"), "point_value": 50.0, "exchange": "CME", "min_stop_ticks": 8, "max_stop_ticks": 32},
        },
        active_symbol="NQ",
    )
    strat_cfg = StrategyConfig(
        ltf_minutes=5,
        min_fvg_ticks=2,
        sl_buffer_ticks=2,
        risk_reward=2.0,
        min_stop_ticks=24,
        max_stop_ticks=45,
    )
    bull = RegimeSnapshot(state=RegimeState.BULLISH)
    t0 = _et(2026, 12, 22, 10, 0)

    def _run_for(sym: str) -> StrategyEvaluation:
        engine = FVGDojiEngine(strat_cfg, contract, symbol=sym)
        # Bullish FVG: b0.high=7000.00, b2.low=7001.50 (6t gap)
        b0 = _bar(t0, "6999.00", "7000.00", "6998.50", "6999.75", symbol=sym)
        b1 = _bar(t0 + timedelta(minutes=5), "6999.75", "7002.50", "6999.75", "7002.25", symbol=sym)
        b2 = _bar(t0 + timedelta(minutes=10), "7002.25", "7003.50", "7001.50", "7003.00", symbol=sym)
        # Doji mitigating [7000.00, 7001.50]: low=7000.50, close=7002.50 -> sl=7000.00-0.50=6999.50 -> 12t stop
        b3 = _bar(t0 + timedelta(minutes=15), "7002.50", "7003.00", "7000.50", "7002.50", symbol=sym)
        engine.on_bar(b0, bull)
        engine.on_bar(b1, bull)
        engine.on_bar(b2, bull)
        return engine.on_bar(b3, bull)

    es_eval = _run_for("ES")
    nq_eval = _run_for("NQ")

    assert es_eval.signal is not None
    assert es_eval.signal.stop_distance_ticks == 12
    assert nq_eval.signal is None
    assert len(nq_eval.rejected) == 1
    assert nq_eval.rejected[0].reason == RejectionReason.STOP_DISTANCE_BOUNDS
    assert "outside [24, 80]" in nq_eval.rejected[0].details

    # Invalid symbol bounds must fail validation
    with pytest.raises(ValueError, match="min_stop_ticks"):
        ContractConfig(
            symbol={"ES": {"tick_size": Decimal("0.25"), "min_stop_ticks": 40, "max_stop_ticks": 10}},
            active_symbol="ES",
        )


def test_directional_doji_filter_rejects_wrong_close_half_without_consuming_fvg() -> None:
    """With require_directional_doji=True, a BUY Doji closing in its bottom half is rejected
    with DOJI_DIRECTION_MISMATCH and leaves the FVG active for a subsequent upper-half Doji.
    """
    contract = ContractConfig(
        symbol={"ES": {"tick_size": Decimal("0.25"), "point_value": 50.0, "exchange": "CME"}},
        active_symbol="ES",
    )
    cfg = StrategyConfig(
        ltf_minutes=5,
        min_fvg_ticks=4,
        max_fvg_ticks=20,
        max_fvg_age_bars=8,
        doji_body_ratio=0.15,
        require_directional_doji=True,
        sl_buffer_ticks=4,
        risk_reward=1.5,
        min_stop_ticks=4,
        max_stop_ticks=40,
    )
    engine = FVGDojiEngine(cfg, contract, symbol="ES")
    bull = RegimeSnapshot(state=RegimeState.BULLISH)
    t0 = _et(2026, 12, 22, 10, 0)

    # Bullish FVG: b0.high=7000.00, b2.low=7001.50 (6t gap in [4, 20])
    engine.on_bar(_bar(t0, "6999.00", "7000.00", "6998.50", "6999.75", symbol="ES"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=5), "6999.75", "7002.50", "6999.75", "7002.25", symbol="ES"), bull)
    engine.on_bar(_bar(t0 + timedelta(minutes=10), "7002.25", "7003.50", "7001.50", "7003.00", symbol="ES"), bull)
    assert len(engine.active_fvgs()) == 1

    # Doji closing near its low (close_pos = 0.25 / 2.50 = 0.10 < 0.50) -> rejected, FVG kept
    bad_doji = _bar(t0 + timedelta(minutes=15), "7000.75", "7003.00", "7000.50", "7000.75", symbol="ES")
    ev_bad = engine.on_bar(bad_doji, bull)
    assert ev_bad.signal is None
    assert len(ev_bad.rejected) == 1
    assert ev_bad.rejected[0].reason == RejectionReason.DOJI_DIRECTION_MISMATCH
    assert len(engine.active_fvgs()) == 1

    # Doji closing in its upper half (close_pos = 2.00 / 2.50 = 0.80 >= 0.50) -> triggers BUY
    good_doji = _bar(t0 + timedelta(minutes=20), "7002.50", "7003.00", "7000.50", "7002.50", symbol="ES")
    ev_good = engine.on_bar(good_doji, bull)
    assert ev_good.signal is not None
    assert ev_good.signal.side == Side.BUY
    assert ev_good.signal.stop_loss == Decimal("6999.00")  # min(7000.50, 7000.00) - 4*0.25
    assert ev_good.signal.stop_distance_ticks == 14
    assert ev_good.signal.take_profit == Decimal("7007.75")  # 7002.50 + 3.50 * 1.5 = 7007.75


def test_per_symbol_fvg_size_bounds_filter_noise_and_spike_gaps() -> None:
    """Per-symbol min_fvg_ticks/max_fvg_ticks reject tiny noise gaps and oversized spike gaps."""
    contract = ContractConfig(
        symbol={
            "NQ": {"tick_size": Decimal("0.25"), "point_value": 20.0, "exchange": "CME", "min_fvg_ticks": 6, "max_fvg_ticks": 40},
            "ES": {"tick_size": Decimal("0.25"), "point_value": 50.0, "exchange": "CME", "min_fvg_ticks": 4, "max_fvg_ticks": 20},
        },
        active_symbol="NQ",
    )
    cfg = StrategyConfig(ltf_minutes=5, min_fvg_ticks=2, max_fvg_ticks=0)
    bull = RegimeSnapshot(state=RegimeState.BULLISH)
    t0 = _et(2026, 12, 22, 10, 0)

    # 24-tick gap: accepted on NQ (in [6, 40]), rejected as spike on ES (> 20)
    nq_engine = FVGDojiEngine(cfg, contract, symbol="NQ")
    es_engine = FVGDojiEngine(cfg, contract, symbol="ES")
    for eng, sym in ((nq_engine, "NQ"), (es_engine, "ES")):
        eng.on_bar(_bar(t0, "7000.00", "7001.00", "6999.50", "7000.50", symbol=sym), bull)
        eng.on_bar(_bar(t0 + timedelta(minutes=5), "7000.50", "7008.00", "7000.50", "7007.50", symbol=sym), bull)
        eng.on_bar(_bar(t0 + timedelta(minutes=10), "7007.50", "7009.00", "7007.00", "7008.50", symbol=sym), bull)

    assert len(nq_engine.active_fvgs()) == 1
    assert len(es_engine.active_fvgs()) == 0

    # 4-tick gap: accepted on ES (>= 4), rejected as noise on NQ (< 6)
    nq_engine2 = FVGDojiEngine(cfg, contract, symbol="NQ")
    es_engine2 = FVGDojiEngine(cfg, contract, symbol="ES")
    for eng, sym in ((nq_engine2, "NQ"), (es_engine2, "ES")):
        eng.on_bar(_bar(t0, "7000.00", "7001.00", "6999.50", "7000.50", symbol=sym), bull)
        eng.on_bar(_bar(t0 + timedelta(minutes=5), "7000.50", "7003.00", "7000.50", "7002.50", symbol=sym), bull)
        eng.on_bar(_bar(t0 + timedelta(minutes=10), "7002.50", "7003.50", "7002.00", "7003.00", symbol=sym), bull)

    assert len(nq_engine2.active_fvgs()) == 0
    assert len(es_engine2.active_fvgs()) == 1

    # Invalid FVG bounds fail validation
    with pytest.raises(ValueError, match="min_fvg_ticks"):
        ContractConfig(
            symbol={"ES": {"tick_size": Decimal("0.25"), "min_fvg_ticks": 25, "max_fvg_ticks": 10}},
            active_symbol="ES",
        )







