# Crypto Forecast for Windows

A desktop app that estimates 95% price limits for the next 200 fifteen-minute candles
(50 hours) of Binance spot pairs. Built with Kivy and packaged with cx_Freeze.

> Educational and statistical tool, not financial advice.

## Requirements

- Windows, 64-bit
- Python 3.11 (only to run from source or build)
- Internet connection to download market data

## Run from source

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Build the EXE

Double-click `build.bat`, or run it from PowerShell:

```powershell
.\build.bat
```

The app is created at `build\CryptoForecast\CryptoForecast.exe`. To move it to another
PC, copy the whole `CryptoForecast` folder.

GitHub Actions also builds it on every push to `main`. Download the
`CryptoForecast-windows` artifact from the run page.

## Using the app

1. Tap **+** to enter up to 5 tickers (e.g. `BTCUSDT ETHUSDT`) and a date range.
2. Tap **Apply & Forecast** or **Refresh**.
3. Click a coin card for details, or **Expand** for the full chart.

| Button | What it does |
|---|---|
| Train | Runs the model on the data in memory |
| Save data / Load data | Stores or reads candles on this PC |
| Save forecast / Load forecast | Stores a forecast and later compares it with new prices |
| Model | Switches between **Forest** (default) and **MLP**. Train or Refresh afterwards |

The window can be resized. Press Esc to go back; on the dashboard it closes the app.

## Models

Both use the last 1,000 candles of close price and RSI14, and need at least 20,000
candles of history.

- **Forest:** a quantile regression forest (Meinshausen, 2006) written in NumPy.
- **MLP:** a small neural network trained with pinball loss, also in NumPy.

The app tests the chosen model on the last 30% of history and reports the share of
candles inside the limits (target 95%) and how often it called the direction correctly.

## Files and data

Settings, saved data, the download cache and `error.log` are in
`%APPDATA%\cryptoforecast`.

## Known limitations

- **Train** reuses data already in memory. After changing dates, use **Refresh**.
- A wide band can score well in testing without being useful.
- News or a new kind of market can push the price far outside the limits.
- The MLP does not train on the most recent part of the history, which it holds out
  to decide when to stop.