# Project Specification: Automated FVG + Doji Futures Trading Bot

Build a complete, production-ready Python 3.12 algorithmic trading application for intraday futures (e.g., `/MES`, `/MNQ`) using a **Fair Value Gap (FVG) + Doji Reversal** state-machine strategy.

## 1. Architecture & File Structure
Generate a clean, modular project with the following structure:
- `config.py`: Typed dataclasses (`StrategyConfig`, `RiskConfig`, `BrokerConfig`) loaded from environment variables (`.env`).
- `strategy.py`: Stateful `FVGDojiEngine` implementing the 3-stage state machine (Imbalance Detection $\rightarrow$ Zone Mitigation $\rightarrow$ Doji Confirmation).
- `broker.py`: Abstract base class `BrokerAdapter` with a complete `PaperBroker` simulator and a clean stub/client interface for live REST/WebSocket streaming (e.g., Schwab / Tradovate / IBKR style).
- `risk_manager.py`: Pre-trade guardrails (max daily loss, max concurrent positions, RTH session filtering, and hard flatten before the 17:00 ET daily futures maintenance halt).
- `backtester.py`: Vectorized/event-driven backtest runner that ingests 1m/5m OHLCV CSV/Parquet data, logs trade metrics (Win Rate, Profit Factor, Max Drawdown, Expectancy), and outputs a trade log CSV.
- `main.py`: Async event loop orchestrating bar ingestion, strategy evaluation, risk validation, and OCO bracket order submission.
- `tests/test_strategy.py`: `pytest` unit tests verifying FVG creation, FVG invalidation, Doji detection, tick-size rounding, and zero lookahead bias.

## 2. Core Strategy Rules (`strategy.py`)
Implement the following exact logic without lookahead bias (evaluate strictly on bar close):
1. **FVG Detection (3-Candle Pattern):**
   - **Bullish FVG:** `bar[i].low - bar[i-2].high >= min_fvg_ticks * tick_size` (Zone: `bottom = bar[i-2].high`, `top = bar[i].low`).
   - **Bearish FVG:** `bar[i-2].low - bar[i].high >= min_fvg_ticks * tick_size` (Zone: `top = bar[i-2].low`, `bottom = bar[i].high`).
2. **Zone Lifecycle & Invalidation:**
   - Track multiple active FVGs in memory.
   - Expire an FVG if `current_bar_idx - created_idx > max_fvg_age_bars`.
   - Invalidate and remove a Bullish FVG if `bar.close < fvg.bottom`; invalidate a Bearish FVG if `bar.close > fvg.top`.
3. **Doji Confirmation & Mitigation:**
   - **Doji Criteria:** `bar_range >= 2 * tick_size` and `abs(close - open) / bar_range <= doji_body_ratio` (default `0.15`).
   - **Bullish Entry (`BUY`):** While scanning active FVGs newest-first, a Doji forms where `bar.low <= fvg.top` and `bar.close >= fvg.bottom`.
   - **Bearish Entry (`SELL`):** While scanning active FVGs newest-first, a Doji forms where `bar.high >= fvg.bottom` and `bar.close <= fvg.top`.
   - Consume/remove the FVG immediately upon triggering a signal so each gap is traded at most once.
4. **Bracket Order Calculation:**
   - Round all prices to the nearest `tick_size` (e.g., `0.25`).
   - **Long:** `entry = close`, `stop_loss = min(bar.low, fvg.bottom) - (sl_buffer_ticks * tick_size)`, `take_profit = entry + (entry - stop_loss) * risk_reward`.
   - **Short:** `entry = close`, `stop_loss = max(bar.high, fvg.top) + (sl_buffer_ticks * tick_size)`, `take_profit = entry - (stop_loss - entry) * risk_reward`.
5. **Trend Filter (Optional Toggle):**
   - Add a configurable `ema_filter_period` (e.g., `50`) so `BUY` signals only fire when `close > EMA` and `SELL` signals only fire when `close < EMA`.

## 3. Execution & Risk Guardrails (`risk_manager.py`)
- **Session Window:** Only allow new entries during configurable America/New_York hours (default `09:30` to `15:45` ET).
- **Daily Kill-Switch:** Halt trading for the rest of the session if realized + unrealized daily PnL breaches `-max_daily_loss_usd` or if consecutive losses hit `max_consecutive_losses`.
- **Auto-Flatten:** Automatically cancel working orders and flatten open positions at `16:45` ET prior to the CME daily maintenance window.
- **Structured Logging:** Log every FVG created, FVG invalidated, signal triggered, and order filled as structured JSON lines to `logs/trades.jsonl`.

## 4. Deliverables & Verification
- Write all files cleanly with full Python 3.12 type annotations and docstrings.
- Include a `requirements.txt` (`pandas`, `numpy`, `pydantic`, `pytz`, `pytest`).
- Run `pytest` to verify all strategy edge cases pass before finishing.