# Project Specification: Automated FVG + Doji Futures Trading Bot (HTF/LTF Heikin-Ashi Regime)

Build a complete, production-ready Python 3.12 algorithmic trading application for intraday futures (e.g., `/MES`, `/MNQ`) using a **Fair Value Gap (FVG) + Doji Reversal** state-machine strategy gated by a **Higher-Timeframe (HTF) Heikin-Ashi Regime Engine**.

## 1. Architecture, Dependency Injection & File Structure
Use **constructor-based Dependency Injection (DI)** with Python `typing.Protocol` interfaces so all core components are decoupled, deterministic in unit tests, and swappable without modifying business logic.
- **No Hidden Globals or Side Effects:** Core domain modules (`regime.py`, `strategy.py`, `risk_manager.py`, `counterfactual.py`) must never read `config.toml`, touch the filesystem directly, call `datetime.now()`, or instantiate concrete brokers/loggers directly. All dependencies (`ClockProtocol`, `EventLoggerProtocol`, `RegimeFilterProtocol`, `RiskManagerProtocol`, `BrokerProtocol`, `MarketDataFeedProtocol`, `CounterfactualTrackerProtocol`, and typed config objects) are injected via `__init__`.
- **Composition Root:** Wire concrete implementations exclusively in `container.py` (factory functions such as `build_runtime_app(settings)` for `paper`/`live` and `build_backtester(settings)`) so swapping brokers (`PaperBroker` $\leftrightarrow$ `RithmicBrokerAdapter`), regime filters, data feeds, or loggers requires zero changes to core logic.

Generate a clean, modular project with the following structure:
- `protocols.py`: `typing.Protocol` interfaces (`ClockProtocol`, `EventLoggerProtocol`, `BarAggregatorProtocol`, `RegimeFilterProtocol`, `StrategyProtocol`, `RiskManagerProtocol`, `BrokerProtocol`, `MarketDataFeedProtocol`, `CounterfactualTrackerProtocol`, `CounterfactualStoreProtocol`) plus shared immutable domain models (`Bar`, `QuoteTick`, `TradeTick`, `FVGZone`, `TradeSignal`, `BracketOrder`, `FillEvent`, `RegimeState`, `RejectionReason`, `CounterfactualRecord`).
- `config.py`: Typed Pydantic Settings (`AppSettings` composing `ContractConfig`, `StrategyConfig`, `RegimeConfig`, `RiskConfig`, `BrokerConfig`, `LoggingConfig`, `CounterfactualConfig`) loaded from `config.toml` (using Python 3.12 stdlib `tomllib` / `pydantic-settings` `TomlConfigSettingsSource`), with environment variables (`.env`) supported for broker/data credentials and runtime overrides.
  - Include futures contract metadata in `ContractConfig`: `symbol` (explicit front-month contract, e.g., `"MESZ6"` / `"MNQZ6"`), `exchange` (default `"CME"`), `tick_size` (e.g., `0.25`), `point_value` (e.g., `5.0` for `/MES`, `2.0` for `/MNQ`), `commission_per_side_usd` (including AMP + CME + $0.10 Rithmic routing fee), and `slippage_ticks`.
  - Include `BrokerConfig` targeting **AMP Futures + Rithmic (`async-rithmic`)**: `execution_mode` (`"paper"` or `"live"`, default `"paper"`), `live_trading_confirmed` (default `False` safety gate), `provider` (default `"rithmic"`), `rithmic_system_name` (e.g., `"Rithmic Paper Trading"` or `"Rithmic 01"`), `rithmic_gateway` (e.g., `"CHICAGO"`), `simulated_latency_ms` (default `50`), `max_quote_staleness_sec` (default `5.0`), and `reconnect_backoff_sec` (credentials `RITHMIC_USER`, `RITHMIC_PASSWORD`, `RITHMIC_APP_NAME`, `RITHMIC_APP_VERSION` loaded strictly via `.env`).
  - Include `LoggingConfig`: `log_dir` (default `"logs"`), `filename_prefix` (default `"trades"`), `timezone` (default `"America/New_York"`), and `rollover_time_et` (default `"00:00"` for EST/ET calendar date rollover; configurable e.g. `"18:00"` for CME session trade-date rollover).
  - Include `CounterfactualConfig`: `enabled` (default `True`), `output_dir` (default `"data"`), `file_format` (`"parquet"` or `"csv"`, default `"parquet"`), and `filename_prefix` (default `"counterfactual_trades"`).
- `config.toml`: Well-documented default project settings file (contract, strategy, regime, risk, broker non-secret, logging, and counterfactual settings).
- `infrastructure.py`: Concrete I/O and clock adapters (`SystemClock`, `SimulatedClock`, `JsonlEventLogger` writing date-rolled files to `logs/<prefix>_YYYY-MM-DD.jsonl` driven by `ClockProtocol` in `America/New_York`, `InMemoryEventLogger`, `FileCounterfactualStore` persisting Parquet/CSV datasets to `data/`, and `InMemoryCounterfactualStore` for tests).
- `market_data.py`: `MarketDataFeedProtocol` implementations: `RithmicMarketDataFeed` (built on `async-rithmic` Protobuf WebSockets: `TICKER_PLANT` for real-time L1 BBO `QuoteTick` and `TradeTick` streaming + tick-aggregated LTF `Bar` emission, and `HISTORY_PLANT` for WebSocket historical warmup bars to seed HTF Heikin-Ashi — **zero REST calls**, **never** mock/synthetic data, and strict single-session login guard) and `HistoricalFileDataFeed` (strictly for offline CSV/Parquet backtests).
- `regime.py`: Event-driven `BarAggregator` (rolls raw LTF bars into closed raw HTF bars with zero lookahead) and swappable `RegimeFilterProtocol` implementations (`NullRegimeFilter`, `EmaRegimeFilter`, `HeikinAshiRegimeFilter`, `CompositeRegimeFilter`) selected via `RegimeMode` (`NONE`, `EMA`, `HTF_HA`, `HTF_HA_EMA`) outputting `RegimeState` (`ANY`, `BULLISH`, `BEARISH`, `NEUTRAL`).
- `strategy.py`: Stateful `FVGDojiEngine` implementing `StrategyProtocol` (Imbalance Detection $\rightarrow$ Zone Mitigation $\rightarrow$ Doji Confirmation) strictly on **raw LTF OHLCV** bars, gated by the active `RegimeState`, with injected config and `EventLoggerProtocol`.
- `broker.py`: `BrokerProtocol` implementations: high-fidelity `PaperBroker` (driven by live Rithmic `TICKER_PLANT` L1 BBO quotes & trade ticks, modeling spread, slippage, latency, commissions, real-time MTM PnL, and atomic OCO brackets) and `RithmicBrokerAdapter` (built on `async-rithmic` WebSocket `ORDER_PLANT` for native bracket/OCO order routing, modifications, cancellations, and `PNL_PLANT` for real-time position & PnL streaming — sharing the single authenticated `RithmicClient` session).
- `risk_manager.py`: `RiskManagerProtocol` implementation with injected `RiskConfig`, `ContractConfig`, `ClockProtocol`, and `EventLoggerProtocol` handling position sizing (fixed contracts or USD risk-per-trade using `point_value`), stop-distance bounds (`min_stop_ticks`, `max_stop_ticks`), pre-trade guardrails (max daily loss, max concurrent positions, RTH session filtering via stdlib `zoneinfo`), and hard flatten before the 17:00 ET daily futures maintenance halt.
- `counterfactual.py`: Shadow-trade simulator implementing `CounterfactualTrackerProtocol` (`CounterfactualTracker` with injected `CounterfactualStoreProtocol`, `ContractConfig`, `ClockProtocol`, and `EventLoggerProtocol`, plus no-op `NullCounterfactualTracker`). Records rejected FVG+Doji candidates, tracks virtual OCO bracket outcomes bar-by-bar on raw LTF bars (hypothetical PnL, MFE/MAE, bars held), and delegates persistence to `CounterfactualStoreProtocol` (`data/`) for post-session filter-alpha analysis.
- `backtester.py`: Event-driven backtest runner accepting injected `BarAggregatorProtocol`, `RegimeFilterProtocol`, `StrategyProtocol`, `RiskManagerProtocol`, `BrokerProtocol`, `CounterfactualTrackerProtocol`, and `EventLoggerProtocol` (sharing the exact same domain components as `main.py`; no vectorized `resample().ffill()` lookahead). Ingests 1m/5m OHLCV CSV/Parquet data via `HistoricalFileDataFeed`, models realistic fills/fees, logs executed + counterfactual metrics (Win Rate, Profit Factor, Max Drawdown, Expectancy, Trade Count, Filter Value Added), supports A/B comparison across `RegimeMode` settings, and outputs executed trade and counterfactual datasets to `data/`.
- `container.py`: Composition root that reads `AppSettings` and assembles wired instances for `paper` (single `RithmicClient` session + `RithmicMarketDataFeed` + `PaperBroker`), `live` (single `RithmicClient` session + `RithmicMarketDataFeed` + `RithmicBrokerAdapter` gated by `live_trading_confirmed`), backtesting, and A/B regime sweeps.
- `main.py`: Thin entry point and `TradingOrchestrator` (taking injected feed, aggregator, regime filter, strategy, risk manager, broker, counterfactual tracker, clock, and logger) running the async event loop for real-time tick/bar ingestion, feed staleness protection, HTF rollup & regime updates, strategy evaluation, risk validation, counterfactual shadow tracking, and OCO bracket submission.
- `tests/test_strategy.py`: `pytest` suite leveraging DI (with `SimulatedClock`, `InMemoryEventLogger`, and deterministic in-memory test fixtures) to verify FVG lifecycle, intra-bar evaluation order, conflicting-zone tie-breaking, Doji detection, tick-size precision & directional rounding, session-gap handling, HTF/LTF zero lookahead bias, Heikin-Ashi warmup/regime classification, isolation of HA prices from execution, `PaperBroker` L1 bid/ask spread/stop/limit/latency/OCO fill accuracy, live-mode safety gate & feed-staleness halt, ET date-rollover log file naming (`tmp_path`), counterfactual shadow-trade tracking & persistence, and risk/orchestrator guardrails.

## 2. HTF/LTF & Heikin-Ashi Regime Engine (`regime.py`)
Implement multi-timeframe regime filtering with strict separation between synthetic regime candles and raw execution candles:
1. **Strict Isolation Rule:**
   - Heikin-Ashi OHLC values must remain strictly encapsulated inside `regime.py` for regime classification only. **Never** pass HA prices into FVG detection, Doji checks, SL/TP calculation, or broker fills.
2. **Zero-Lookahead `BarAggregator`:**
   - Configurable `ltf_minutes` and `htf_minutes` (recommended 3x–5x ratio, e.g., `1m` LTF + `5m` HTF or `5m` LTF + `15m` HTF).
   - Aggregate raw LTF bars into clock-aligned HTF bars (`America/New_York`). Emit a completed HTF bar only on period close so an LTF bar at time $t$ can only observe HTF bars with `htf_close_time <= t` (never an in-progress HTF bar).
3. **Heikin-Ashi Calculation & Warmup (Closed HTF Bars Only):**
   - `ha_close = (open + high + low + close) / 4`
   - `ha_open = (prev_ha_open + prev_ha_close) / 2` (seed bar 0 with `(open + close) / 2`)
   - `ha_high = max(high, ha_open, ha_close)`, `ha_low = min(low, ha_open, ha_close)`
   - Enforce a configurable `ha_warmup_bars` gate (default `20` closed HTF bars, seeded from prior Globex/pre-market bars when present) returning `RegimeState.NEUTRAL` until warmed up.
4. **3-State HA Regime Classification (Pullback-Wick Tolerant):**
   - Compute `ha_range = ha_high - ha_low`, `ha_body = abs(ha_close - ha_open)`. If `ha_range <= 0`, emit `NEUTRAL`.
   - **`BULLISH`:** `ha_close > ha_open` for at least `ha_confirm_bars` (default `1`) consecutive closed HTF bars, `ha_body / ha_range >= ha_min_body_ratio` (default `0.35`), and lower wick `(ha_open - ha_low) / ha_range <= ha_max_opposing_wick_ratio` (default `0.25`) so normal LTF pullbacks do not prematurely invalidate the trend.
   - **`BEARISH`:** `ha_close < ha_open` for at least `ha_confirm_bars` consecutive closed HTF bars, `ha_body / ha_range >= ha_min_body_ratio`, and upper wick `(ha_high - ha_open) / ha_range <= ha_max_opposing_wick_ratio`.
   - **`NEUTRAL` (Chop / Indecision):** All other states (small bodies, two-sided wicks, color flips) — suppresses new entries without deleting still-valid FVGs (add optional `clear_fvgs_on_regime_flip: bool = False`).
5. **Pluggable `RegimeMode` (for A/B Backtesting):**
   - `NONE`: Emit `RegimeState.ANY` (allow both directions).
   - `EMA`: Configurable `ema_filter_period` (e.g., `50`) on raw bars (`BUY` when `close > EMA`, `SELL` when `close < EMA`).
   - `HTF_HA`: Gate entries strictly by HTF Heikin-Ashi `RegimeState`.
   - `HTF_HA_EMA`: Require both HTF HA and EMA filters to agree; otherwise emit `NEUTRAL`.

## 3. Core Strategy Rules (`strategy.py`)
Evaluate strictly on **raw LTF bar close** with zero lookahead bias, using integer ticks or `Decimal` for all tick/gap comparisons to eliminate floating-point drift.

### Exact Per-Bar Evaluation Order (on bar `i` close)
1. **Session Boundary Check:**
   - If the timestamp delta from bar `i-1` to bar `i` exceeds the expected LTF interval (e.g., overnight/maintenance halt or data gap), reset the 3-candle rolling pattern buffer so cross-session gaps never create artificial FVGs.
2. **Zone Expiration:**
   - Expire any active FVG where `current_bar_idx - created_idx > max_fvg_age_bars`.
3. **Zone Invalidation:**
   - Remove a Bullish FVG if `bar.close < fvg.bottom`; remove a Bearish FVG if `bar.close > fvg.top`.
4. **Doji Confirmation & Zone Mitigation (Against Previously Active FVGs Only):**
   - **Doji Criteria:** `bar_range >= min_doji_range_ticks * tick_size` (default `2`) and `abs(close - open) / bar_range <= doji_body_ratio` (default `0.15`).
   - **Zone Touch:**
     - Bullish candidate: `bar.low <= fvg.top` and `bar.close >= fvg.bottom`.
     - Bearish candidate: `bar.high >= fvg.bottom` and `bar.close <= fvg.top`.
   - **Conflict & Priority Handling:** Scan active FVGs newest-first across a unified list. If the same Doji bar mitigates both a valid Bullish FVG and a valid Bearish FVG, skip the bar (no ambiguous signal).
   - **Regime Gate:** Emit `BUY` only if `regime in (RegimeState.BULLISH, RegimeState.ANY)`; emit `SELL` only if `regime in (RegimeState.BEARISH, RegimeState.ANY)`. Suppress entries when `regime == RegimeState.NEUTRAL`.
   - **Single-Use Consumption:** Immediately consume/remove the triggered FVG upon emitting a signal so each gap is traded at most once.
5. **FVG Detection (3-Candle Pattern from Contiguous Bars `i-2, i-1, i`):**
   - Run *after* mitigation checks so bar `i` can never immediately trigger the FVG it just created.
   - **Bullish FVG:** `bar[i].low - bar[i-2].high >= min_fvg_ticks * tick_size` (Zone: `bottom = bar[i-2].high`, `top = bar[i].low`).
   - **Bearish FVG:** `bar[i-2].low - bar[i].high >= min_fvg_ticks * tick_size` (Zone: `top = bar[i-2].low`, `bottom = bar[i].high`).
   - Track multiple active FVGs in memory.

### Bracket Order Calculation (Raw LTF Prices Only)
- **Directional Tick Rounding:** Round `stop_loss` *outward* away from entry (floor to `tick_size` for longs; ceil to `tick_size` for shorts) and `take_profit` conservatively inward to `tick_size`.
- **Long:** `signal_price = close`, `stop_loss = floor_tick(min(bar.low, fvg.bottom) - sl_buffer_ticks * tick_size)`, `take_profit = floor_tick(signal_price + (signal_price - stop_loss) * risk_reward)`.
- **Short:** `signal_price = close`, `stop_loss = ceil_tick(max(bar.high, fvg.top) + sl_buffer_ticks * tick_size)`, `take_profit = ceil_tick(signal_price - (stop_loss - signal_price) * risk_reward)`.
- **Stop-Distance Guardrail:** Reject the signal if `stop_distance_ticks < min_stop_ticks` or `stop_distance_ticks > max_stop_ticks`.

## 4. Real-Time Paper & Live Execution — AMP Futures + Rithmic (`market_data.py`, `broker.py`)
1. **Pure WebSocket Rithmic Architecture (Zero REST Calls, No Mock Data Ever):**
   - Standardize on **AMP Futures via Rithmic R | Protocol API (`async-rithmic`)**, running Protobuf over persistent WebSockets across Rithmic's four plants (`TICKER_PLANT` for L1 BBO/trades, `HISTORY_PLANT` for WebSocket HTF warmup bars, `ORDER_PLANT` for native bracket/OCO order routing, and `PNL_PLANT` for real-time position/PnL streaming) — **zero REST API polling or HTTP price calls**.
   - **Single-Session CME Compliance:** Share one authenticated `RithmicClient` session via DI across `RithmicMarketDataFeed` and `RithmicBrokerAdapter` so the application never opens duplicate `TICKER_PLANT` market-data logins on the same User ID.
   - **No Mock Data Ever:** Both `paper` and `live` runtime modes must stream real-time CME market data (`Rithmic Paper Trading` / production CME feed — **never** `Rithmic Test` synthetic feeds, random-walk generators, or mock fallbacks during trading runs). If credentials are missing, authentication fails, or the WebSocket feed disconnects/exceeds `max_quote_staleness_sec`, fail fast or halt new entries, log the health event, and reconnect with exponential backoff.
2. **High-Fidelity Real-Time `PaperBroker`:**
   - Feeds live `TICKER_PLANT` `QuoteTick` (top-of-book `bid`/`ask` + sizes) and `TradeTick` (`last` price/size) directly into the paper matching engine to mirror real futures fills:
     - **Market Orders:** Long entries fill at live `ask + slippage_ticks * tick_size`; short entries fill at live `bid - slippage_ticks * tick_size` (capturing actual live bid-ask spread).
     - **Stop Orders (SL):** Trigger on real-time trade or quote touch (`last <= stop_price` or `bid <= stop_price` for longs; `last >= stop_price` or `ask >= stop_price` for shorts) and fill at the adverse live quote plus slippage.
     - **Limit Orders (TP):** Apply conservative trade-through / quote-cross fills (`bid >= limit_price` or `last > limit_price` for longs; `ask <= limit_price` or `last < limit_price` for shorts) rather than optimistic touch-only fills.
     - **Latency, Fees & OCO Atomicity:** Enforce configurable `simulated_latency_ms` before newly submitted orders become eligible for fills, cancel the OCO sibling leg atomically on fill, deduct `commission_per_side_usd` per side, and compute live mark-to-market unrealized PnL from current `bid` (for longs) / `ask` (for shorts).
3. **Live Mode Parity & Safety Gate:**
   - Switching `execution_mode` between `"paper"` and `"live"` changes **only** the injected `BrokerProtocol` in `container.py` (`PaperBroker` vs. `RithmicBrokerAdapter`); market data ingestion, HTF aggregation, regime filtering, strategy logic, risk checks, and counterfactual tracking run identically in both modes.
   - `container.py` must refuse to instantiate `RithmicBrokerAdapter` unless `execution_mode == "live"`, `live_trading_confirmed is True`, and Rithmic credentials (`RITHMIC_USER`, `RITHMIC_PASSWORD`) are present in the environment, and must reject `Rithmic Test` system names in `paper`/`live` trading modes.

## 5. Risk Guardrails, Counterfactuals & Backtesting (`risk_manager.py`, `counterfactual.py`, `backtester.py`)
- **Position Sizing:** Support `FIXED` contracts or `RISK_USD` sizing (`max(0, floor(risk_per_trade_usd / (stop_distance_pts * point_value)))`; reject trade if sized to `0`).
- **Session Window:** Only allow new entries during configurable `America/New_York` hours (default `09:30` to `15:45` ET) using stdlib `zoneinfo.ZoneInfo`.
- **Daily Kill-Switch:** Halt new entries for the rest of the session if realized + unrealized daily USD PnL breaches `-max_daily_loss_usd` or consecutive losses hit `max_consecutive_losses`.
- **Auto-Flatten:** Automatically cancel working orders and flatten open positions at `16:45` ET prior to the CME daily maintenance halt.
- **Realistic Backtest Fills:** Fill market entries at `next_bar.open ± slippage_ticks * tick_size` (with an optional config flag for bar-close diagnostic fills), deduct `commission_per_side_usd` on entry and exit, and apply a conservative **worst-case SL-first tie-breaker** whenever a subsequent bar's `[low, high]` spans both `stop_loss` and `take_profit`.
- **Counterfactual Trade Data (`data/`):** Whenever a raw LTF FVG + Doji setup is blocked by a filter or guardrail (`REGIME_NEUTRAL`, `REGIME_MISMATCH`, `STOP_DISTANCE_BOUNDS`, `OUTSIDE_SESSION_WINDOW`, `MAX_CONCURRENT_POSITIONS`, `DAILY_KILL_SWITCH`, `ZERO_CONTRACT_SIZE`), register it with the injected `CounterfactualTrackerProtocol` (deduplicated per `fvg_id` + bar timestamp). Simulate its virtual OCO bracket on subsequent raw LTF bars using the identical fill (`next_bar.open ± slippage`), commission, worst-case SL-first tie-breaker, and `16:45` ET auto-flatten rules. Persist rich analysis records (signal/fill/exit timestamps & prices, `rejection_reason`, `regime_state`, HTF HA body/wick ratios, FVG size/age, Doji body ratio, hypothetical PnL in ticks & net USD, MFE/MAE ticks, `bars_held`, `exit_reason`) to `data/` using ET date-rolled filenames (`data/counterfactual_trades_YYYY-MM-DD.<parquet|csv>` for live/paper runs and `data/backtest_counterfactuals_<run_id>.<parquet|csv>` for backtests), auto-creating `data/` if needed.
- **Structured Logging & ET Date Rollover:** Emit every FVG created, FVG expired/invalidated, HTF regime transition, signal triggered/rejected, counterfactual resolved, and order filled through the injected `EventLoggerProtocol`. `JsonlEventLogger` writes structured JSON lines into `logs/` using the EST/ET date-rolled naming convention `logs/trades_YYYY-MM-DD.jsonl`, computing the active date from the event timestamp / injected `ClockProtocol` converted to `America/New_York` (rolling over cleanly at `rollover_time_et`, flushing/closing the previous file, and auto-creating `logs/`). Unit tests inject `InMemoryEventLogger` (and test rollover with `SimulatedClock` + `tmp_path`).

## 6. Deliverables & Verification
- Write all files cleanly with full Python 3.12 type annotations and docstrings.
- Include a `pyproject.toml` (PEP 621 metadata, `requires-python = ">=3.12"`, dependencies: `async-rithmic`, `pandas`, `numpy`, `pyarrow`, `pydantic`, `pydantic-settings`, `tzdata`; `[project.optional-dependencies]` `dev = ["pytest"]`; and `[tool.pytest.ini_options]`) instead of `requirements.txt`.
- Run `pytest` and ensure all unit tests pass before finishing.
