"""Web dashboard package for Automated FVG + Doji Futures Trading Bot."""

from dashboard.app import create_app
from dashboard.controller import FuturesBotController

__all__ = ["FuturesBotController", "create_app"]
