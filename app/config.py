"""
Application configuration.

Imported by main.py and the dashboard.
"""

APP_NAME = "Crypto Forecaster v1"

# Binance spot tickers loaded when the app starts. The Tickers field on the
# dashboard replaces these with whatever the user types.
ASSETS = ["BTCUSDT"]

# Most tickers one refresh will accept. Every ticker runs its own search and backtest on the phone.
MAX_TICKERS = 5

# Candles are downloaded at this interval. 4h and 1h are built from these.
INTERVAL = "15m"
BAR_MINUTES = 15

# Timeframes the user can pick in Settings: name -> length in minutes.
TIMEFRAMES = {"4h": 240, "1h": 60, "15m": 15}
DEFAULT_TIMEFRAME = "15m"

# Dark background colour (RGBA, 0-1).
BG_COLOR = (0.05, 0.06, 0.08, 1)