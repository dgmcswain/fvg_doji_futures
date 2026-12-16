"""Flask web application and SSE server for the FVG + Doji Futures Trading Bot."""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from pydantic import ValidationError

from dashboard.controller import FuturesBotController

DEFAULT_HOST: str = "192.168.1.217"
DEFAULT_PORT: int = 16780


def create_app(
    *,
    controller: FuturesBotController | None = None,
    config_path: Path = Path("config.toml"),
    dotenv_path: Path = Path(".env"),
) -> Flask:
    """Create and configure the Flask dashboard application with injected controller."""
    dash_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(dash_dir / "templates"),
        static_folder=str(dash_dir / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False

    bot_controller = controller or FuturesBotController(
        config_path=config_path,
        dotenv_path=dotenv_path,
    )
    app.extensions["bot_controller"] = bot_controller

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return send_from_directory(
            str(dash_dir / "static"),
            "favicon.svg",
            mimetype="image/svg+xml",
        )

    @app.get("/")
    def index() -> str:
        overview = bot_controller.get_overview()
        return render_template(
            "index.html",
            cfg=overview["config"],
            raw_toml=bot_controller.read_raw_toml(),
            overview=overview,
        )

    @app.get("/api/overview")
    def api_overview() -> Response:
        return jsonify(bot_controller.get_overview())

    @app.get("/api/bot/status")
    def api_bot_status() -> Response:
        return jsonify(bot_controller.get_status())

    @app.post("/api/bot/start")
    def api_bot_start() -> tuple[Response, int] | Response:
        body: dict[str, Any] = request.get_json(silent=True) or {}
        confirm_live = bool(body.get("confirm_live", False))
        try:
            status = bot_controller.start(confirm_live=confirm_live)
            return jsonify({"ok": True, "status": status})
        except (PermissionError, ValueError, ImportError, ConnectionError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Failed to start bot: {exc}"}), 500

    @app.post("/api/bot/stop")
    def api_bot_stop() -> Response:
        status = bot_controller.stop()
        return jsonify({"ok": True, "status": status})

    @app.post("/api/positions/panic-close")
    def api_panic_close() -> Response:
        result = bot_controller.panic_flatten_all()
        return jsonify({"ok": True, **result})

    @app.get("/api/config")
    def api_get_config() -> Response:
        return jsonify(
            {
                "config": bot_controller.settings_to_structured_dict(),
                "raw_toml": bot_controller.read_raw_toml(),
            }
        )

    @app.post("/api/config/toml")
    def api_save_toml() -> tuple[Response, int] | Response:
        body: dict[str, Any] = request.get_json(silent=True) or {}
        raw_toml = body.get("raw_toml")
        if not isinstance(raw_toml, str) or not raw_toml.strip():
            return jsonify({"ok": False, "error": "raw_toml must be a non-empty string"}), 400
        try:
            bot_controller.save_raw_toml(raw_toml)
            return jsonify(
                {
                    "ok": True,
                    "config": bot_controller.settings_to_structured_dict(),
                    "raw_toml": bot_controller.read_raw_toml(),
                }
            )
        except (tomllib.TOMLDecodeError, ValidationError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/config/structured")
    def api_save_structured() -> tuple[Response, int] | Response:
        body: dict[str, Any] = request.get_json(silent=True) or {}
        updates = body.get("updates")
        if not isinstance(updates, dict) or not updates:
            return jsonify({"ok": False, "error": "updates payload must be a non-empty object"}), 400
        try:
            new_toml, _ = bot_controller.save_structured_config(updates)
            return jsonify(
                {
                    "ok": True,
                    "config": bot_controller.settings_to_structured_dict(),
                    "raw_toml": new_toml,
                }
            )
        except (tomllib.TOMLDecodeError, ValidationError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.get("/api/candles/<symbol>")
    def api_candles(symbol: str) -> Response:
        timeframe = request.args.get("tf", "1M")
        return jsonify(bot_controller.get_candles(symbol=symbol, timeframe=timeframe))

    @app.post("/api/backtest/run")
    def api_backtest_run() -> tuple[Response, int] | Response:
        body: dict[str, Any] = request.get_json(silent=True) or {}
        data_path = str(body.get("data_path") or "").strip()
        if not data_path:
            return jsonify({"ok": False, "error": "data_path is required"}), 400
        ab_sweep = bool(body.get("ab_sweep", False))
        symbol = body.get("symbol") or None
        try:
            out = bot_controller.run_backtest_file(data_path, ab_sweep=ab_sweep, symbol=symbol)
            return jsonify({"ok": True, **out})
        except (FileNotFoundError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Backtest failed: {exc}"}), 500

    @app.get("/api/stream")
    def api_stream() -> Response:
        """Server-Sent Events (SSE) live telemetry stream (supports ?once=1 for tests)."""
        once = request.args.get("once") == "1"

        def _event_generator() -> Iterator[str]:
            while True:
                payload = bot_controller.get_overview()
                yield f"event: overview\ndata: {json.dumps(payload)}\n\n"
                if once:
                    break
                time.sleep(2.0)

        return Response(
            _event_generator(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main() -> None:
    """CLI runner for launching the FVG + Doji Futures Dashboard."""
    parser = argparse.ArgumentParser(description="FVG + Doji Futures Bot Dashboard")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 192.168.1.217)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 16780)")
    parser.add_argument("--config", type=Path, default=Path("config.toml"), help="Path to config.toml")
    parser.add_argument("--env", type=Path, default=Path(".env"), help="Path to .env")
    args = parser.parse_args()

    app = create_app(config_path=args.config, dotenv_path=args.env)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
