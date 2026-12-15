"""Unit & integration tests for the Flask FVG + Doji Futures Dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from dashboard.app import create_app
from dashboard.controller import FuturesBotController
from infrastructure import SimulatedClock
from protocols import Bar, QuoteTick

ET = ZoneInfo("America/New_York")


def _et(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ET).astimezone(timezone.utc)


def _write_temp_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "config.toml"
    log_dir = (tmp_path / "logs").as_posix()
    data_dir = (tmp_path / "data").as_posix()
    cfg_path.write_text(
        f"""
[contract]
active_symbol = "MES"
roll_days_before_expiry = 8
default_exchange = "CME"
default_point_value = 5.0
commission_per_side_usd = 0.72
slippage_ticks = 1

[contract.symbol]
MES = {{ tick_size = "0.25", point_value = 5.0, exchange = "CME" }}
ES  = {{ tick_size = "0.25", point_value = 50.0, exchange = "CME" }}
MNQ = {{ tick_size = "0.25", point_value = 2.0, exchange = "CME" }}
NQ  = {{ tick_size = "0.25", point_value = 20.0, exchange = "CME" }}

[strategy]
ltf_minutes = 1
min_fvg_ticks = 2
max_fvg_age_bars = 30
min_doji_range_ticks = 2
doji_body_ratio = 0.15
sl_buffer_ticks = 2
risk_reward = 2.0
min_stop_ticks = 4
max_stop_ticks = 40

[regime]
mode = "HTF_HA"
htf_minutes = 5
ha_warmup_bars = 4
ha_confirm_bars = 1
ha_min_body_ratio = 0.35
ha_max_opposing_wick_ratio = 0.25
ema_filter_period = 10
ema_timeframe = "LTF"

[risk]
sizing_mode = "RISK_USD"
fixed_contracts = 1
risk_per_trade_usd = 100.0
max_daily_loss_usd = 300.0
max_consecutive_losses = 3
max_concurrent_positions = 1
timezone = "America/New_York"
session_start_et = "09:30"
session_end_et = "15:45"
auto_flatten_et = "16:45"

[broker]
execution_mode = "paper"
live_trading_confirmed = false
paper_starting_balance_usd = 10000.0
provider = "schwab"
callback_url = "https://127.0.0.1"
tokens_db = "~/.schwabdev/tokens.db"
stream_all_symbols = true
simulated_latency_ms = 50
max_quote_staleness_sec = 5.0
reconnect_backoff_sec = 2.0

[logging]
log_dir = "{log_dir}"
filename_prefix = "trades"
timezone = "America/New_York"
rollover_time_et = "00:00"

[counterfactual]
enabled = true
output_dir = "{data_dir}"
file_format = "parquet"
filename_prefix = "counterfactual_trades"
""",
        encoding="utf-8",
    )
    return cfg_path


def test_dashboard_index_overview_radar_and_no_mock_data(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    clock = SimulatedClock(_et(2026, 12, 15, 10, 15))
    controller = FuturesBotController(config_path=cfg_path, dotenv_path=tmp_path / ".env", clock=clock)
    app = create_app(controller=controller)
    client = app.test_client()

    # HTML index renders cleanly
    res_html = client.get("/")
    assert res_html.status_code == 200
    assert b"FVG + Doji Futures Bot" in res_html.data
    assert b"McSwain Trading Operations LLC" in res_html.data

    # Overview reflects SPX/QQQ cash-settled roots with dynamically resolved Schwab front-months (/H27)
    res_ov = client.get("/api/overview")
    assert res_ov.status_code == 200
    ov = res_ov.get_json()
    assert ov["status"]["active_root"] == "MES"
    assert ov["status"]["resolved_symbol"] == "/MESH27"
    assert ov["status"]["session_phase"] == "RTH ENTRY WINDOW OPEN"

    radar_by_root = {r["root"]: r for r in ov["radar"]}
    assert set(radar_by_root.keys()) == {"MES", "ES", "MNQ", "NQ"}
    assert radar_by_root["MES"]["resolved_symbol"] == "/MESH27"
    assert radar_by_root["MNQ"]["resolved_symbol"] == "/MNQH27"
    # Strictly no synthetic/mock quotes when Schwab stream is off
    assert radar_by_root["MES"]["mark"] is None
    assert radar_by_root["MES"]["bid"] is None


def test_dashboard_start_blocks_without_schwab_credentials(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    clock = SimulatedClock(_et(2026, 12, 15, 10, 15))
    controller = FuturesBotController(config_path=cfg_path, dotenv_path=tmp_path / ".env", clock=clock)
    app = create_app(controller=controller)
    client = app.test_client()

    res = client.post("/api/bot/start", json={"confirm_live": False})
    assert res.status_code == 400
    body = res.get_json()
    assert body["ok"] is False
    assert "Missing Schwab credentials" in body["error"]


def test_dashboard_structured_and_raw_toml_config_persistence(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    clock = SimulatedClock(_et(2026, 12, 15, 10, 15))
    controller = FuturesBotController(config_path=cfg_path, dotenv_path=tmp_path / ".env", clock=clock)
    app = create_app(controller=controller)
    client = app.test_client()

    # Valid structured update switches active_symbol to MNQ, regime.mode to HTF_HA_EMA, and starting balance to $25k
    res = client.post(
        "/api/config/structured",
        json={
            "updates": {
                "contract": {"active_symbol": "MNQ"},
                "regime": {"mode": "HTF_HA_EMA"},
                "broker": {"paper_starting_balance_usd": 25000.0},
            }
        },
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["config"]["contract"]["active_symbol"] == "MNQ"
    assert body["config"]["regime"]["mode"] == "HTF_HA_EMA"
    assert body["config"]["broker"]["paper_starting_balance_usd"] == 25000.0

    # Invalid structured update (htf_minutes=7 not multiple of ltf_minutes=2) must be rejected
    res_bad = client.post(
        "/api/config/structured",
        json={"updates": {"strategy": {"ltf_minutes": 2}, "regime": {"htf_minutes": 7}}},
    )
    assert res_bad.status_code == 400
    assert res_bad.get_json()["ok"] is False

    # Raw TOML save & validation
    raw = body["raw_toml"].replace('active_symbol = "MNQ"', 'active_symbol = "ES"')
    res_raw = client.post("/api/config/toml", json={"raw_toml": raw})
    assert res_raw.status_code == 200
    assert res_raw.get_json()["config"]["contract"]["active_symbol"] == "ES"


def test_dashboard_jsonl_calendar_counterfactuals_candles_sse_and_backtest(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    clock = SimulatedClock(_et(2026, 12, 15, 10, 15))

    # Seed an ET-rolled JSONL log file with one winning exit fill
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fill_rec = {
        "timestamp": _et(2026, 12, 15, 10, 5).isoformat(),
        "trading_date_et": "2026-12-15",
        "event_type": "order_filled",
        "order_id": "ORD-000001",
        "symbol": "MESH7",
        "side": "SELL",
        "quantity": 1,
        "fill_price": "5905.50",
        "commission_usd": 0.72,
        "is_exit": True,
        "exit_reason": "TAKE_PROFIT",
        "realized_pnl_usd": 42.56,
    }
    (log_dir / "trades_2026-12-15.jsonl").write_text(json.dumps(fill_rec) + "\n", encoding="utf-8")

    # Seed a counterfactual Parquet file in data/ showing avoided loss (-$25 -> +$25 filter alpha)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "signal_id": "SIG-1",
                "fvg_id": "FVG-1",
                "symbol": "MESH7",
                "side": "BUY",
                "rejection_reason": "REGIME_NEUTRAL",
                "signal_timestamp": _et(2026, 12, 15, 10, 10).isoformat(),
                "exit_reason": "STOP_LOSS",
                "mfe_ticks": 2,
                "mae_ticks": 8,
                "hypothetical_net_pnl_usd": -25.0,
            }
        ]
    ).to_parquet(data_dir / "counterfactual_trades_2026-12-15.parquet", index=False)

    controller = FuturesBotController(config_path=cfg_path, dotenv_path=tmp_path / ".env", clock=clock)

    # Push live tick/bar into controller and verify /api/candles + /api/stream?once=1
    t0 = _et(2026, 12, 15, 10, 1)
    controller.ingest_live_market_event(
        QuoteTick(timestamp=t0, bid=Decimal("5900.00"), ask=Decimal("5900.25"), symbol="/MESH27")
    )
    controller.ingest_live_market_event(
        Bar(
            timestamp=t0,
            open=Decimal("5900.00"),
            high=Decimal("5901.00"),
            low=Decimal("5899.50"),
            close=Decimal("5900.75"),
            volume=120,
            symbol="/MESH27",
        )
    )

    app = create_app(controller=controller)
    client = app.test_client()

    ov = client.get("/api/overview").get_json()
    assert ov["daily_calendar"]["2026-12-15"]["net_pnl"] == 42.56
    assert ov["kpi"]["starting_balance_usd"] == 10000.0
    assert ov["kpi"]["account_equity_usd"] == 10042.56
    assert ov["kpi"]["high_water_mark_usd"] == 10042.56
    assert ov["kpi"]["cumulative_pnl_usd"] == 42.56
    assert ov["counterfactual_summary"]["filter_value_added_usd"] == 25.0
    mes_radar = next(r for r in ov["radar"] if r["root"] == "MES")
    assert mes_radar["bid"] == 5900.0
    assert mes_radar["ask"] == 5900.25

    candles = client.get("/api/candles/MES?tf=1M").get_json()
    assert candles["resolved_symbol"] == "/MESH27"
    assert len(candles["bars"]) == 1
    assert candles["bars"][0]["close"] == 5900.75

    sse_res = client.get("/api/stream?once=1")
    assert sse_res.status_code == 200
    assert b"event: overview" in sse_res.data

    # Test /api/backtest/run with a temporary historical Parquet dataset
    bars_rows = []
    px = Decimal("5900.00")
    t_start = _et(2026, 12, 15, 9, 31)
    for i in range(30):
        bars_rows.append(
            {
                "timestamp": (t_start + timedelta(minutes=i)).isoformat(),
                "open": float(px),
                "high": float(px + Decimal("1.00")),
                "low": float(px),
                "close": float(px + Decimal("0.75")),
                "volume": 100,
            }
        )
        px += Decimal("0.75")
    pq_file = data_dir / "mes_sample.parquet"
    pd.DataFrame(bars_rows).to_parquet(pq_file, index=False)

    bt_res = client.post(
        "/api/backtest/run",
        json={"data_path": pq_file.as_posix(), "ab_sweep": True, "symbol": "MES"},
    )
    assert bt_res.status_code == 200
    bt_json = bt_res.get_json()
    assert bt_json["ok"] is True
    assert bt_json["mode"] == "ab"
    assert len(bt_json["results"]) == 4
