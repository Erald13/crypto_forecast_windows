# Crypto Forecast for Windows

A desktop app that estimates 95% price limits for the next 50 four-hour candles
(200 hours) of Binance spot pairs. Built with Kivy and packaged with cx_Freeze.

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
| Save data / Load data | Saves candles as a new file; Load shows a list with Delete |
| Save forecast / Load forecast | Saves a forecast as a new file; Load shows a list with Delete and compares with new prices |
| Save model / Load model | Saves the trained model; a saved one can forecast or be retrained on newer candles |
| Settings | Sets input length, target length and features |
| Model | Switches between **Quantile** (default) and **Gaussian** output. Train or Refresh afterwards |

The window can be resized. Press Esc to go back; on the dashboard it closes the app.

## Models

A PatchTST encoder (PyTorch, CPU) reads the last 100 candles of close and RSI14 and
predicts all 50 future candles at once. At least 3,000 candles of history are needed.

- **Quantile** (default): trained with pinball loss.
- **Gaussian:** predicts a mean and standard deviation, trained with negative log likelihood.

The app tests the chosen output on the last 30% of history.

## Files and data

Settings, saved data, the download cache and `error.log` are in
`%APPDATA%\cryptoforecast`.

## Known limitations

- **Train** reuses data already in memory. After changing dates, use **Refresh**.
- A wide band can score well in testing without being useful.
- News or a new kind of market can push the price far outside the limits.
- The most recent 15% of training cases are used only to decide when to stop.