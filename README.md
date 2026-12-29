<p align="center">
  <img src="icon.png" alt="Crypto Forecast icon" width="128">
</p>

# Crypto Forecast for Windows

A desktop app that estimates 95% price limits for Binance spot pairs on **4h candles**,
using a PatchTST encoder. By default it reads 100 candles and predicts the next 50
(200 hours). Built with Kivy and PyTorch, and packaged with cx_Freeze.

> Educational and statistical tool, not financial advice.

## Screenshot

<p align="center">
  <img src="screenshot.png" alt="Expanded BTC chart with 95% limits and later actual prices" width="800">
</p>

A saved BTC forecast loaded later. Blue is the price before the forecast and white is
what happened afterwards. Green lines are the 95% limits and the dashed line is the
median. **Now** shows the latest price, not the price when the forecast was made.

## Requirements

- Windows, 64-bit
- Python 3.11 to run from source or build
- Microsoft Visual C++ Redistributable (x64), needed by PyTorch
- Internet connection to download market data

## Run from source

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Build the EXE

Run `build.bat`. The app is created at `build\CryptoForecast\CryptoForecast.exe`.
To move it to another PC, copy the whole `CryptoForecast` folder.

GitHub Actions also builds on every push to `main`. Download the
`CryptoForecast-windows` artifact from the run page (kept for 14 days).

## Using the app

1. Tap **+** to enter up to 5 tickers (e.g. `BTCUSDT ETHUSDT`) and a date range.
2. Tap **Apply & Forecast** or **Refresh**. This downloads data and trains the model.
3. Click a coin card for details, or **Expand** for the full chart.

| Button | What it does |
|---|---|
| Train | Trains on the data in memory |
| Save data / Load data | Saves candles as a new file, or loads one from the list |
| Save forecast / Load forecast | Saves a forecast, or loads one and compares it with new prices |
| Save model / Load model | Saves a trained model; a saved one can **Forecast** or **Retrain** |
| Settings | Sets input length, target length and features |
| Model | Switches between **Quantile** (default) and **Gaussian** output |

Every saved list has a **Delete** button, which asks for confirmation.
Press Esc to go back; on the dashboard it closes the app.

## Model

A PatchTST encoder cuts each input series into overlapping patches. All channels share
one Transformer encoder, and a small head predicts every future candle at once.

- **Quantile:** predicts percentile levels, trained with pinball loss.
- **Gaussian:** predicts a mean and standard deviation, trained with negative log likelihood.

| Setting | Range | Default |
|---|---|---|
| Input length | 20 to 500 candles | 100 |
| Target length | 1 to 200 candles | 50 |

Close price is always an input. Optional features:

- **Recommended (default):** RSI 14, relative volume, high-low range, taker buy ratio
- **Others:** volatility change, gap from EMA 50, MACD histogram, rate of change 9,
  Bollinger position, candle body, relative trade count

The recommendations are starting points and have not been tested against each other.

At least 3,000 usable candles are needed. The default history is 48 months.

## Testing and retraining

- **Train** tests the model on the last 30% of history, then trains a final model.
  It reports how many prices fell inside the limits (target 95%) and how often the
  direction was right.
- **Retrain** continues from saved weights for 3 epochs on the loaded history. If there
  are enough new candles, the saved model is tested on them first.
- A saved model keeps its own lengths and features, whatever Settings says.
- **Forecast** and **Retrain** use the candles in memory (for example after **Load data**),
  and download only if there are none. **Forecast** can apply a model to another coin's data.

## Project layout

```text
main.py                 app entry point
setup.py, build.bat     build scripts
app/data/               download, cleaning, saved files
app/forecasting/        features, PatchTST, forecaster, saved models
app/ui/                 screens, components, styling
```

## Files and data

Settings, saved data and forecasts, models, the download cache and `error.log`
are in `%APPDATA%\cryptoforecast`.

## Known limitations

- **Train** reuses data in memory. After changing dates, use **Refresh**.
- Gaps in the candle data are not handled; rows on both sides are treated as consecutive.
- After **Load forecast**, the percentage range can be relative to the old price.
- A wide band can score well in testing without being useful.
- Long targets give few test windows, so their results are less reliable.
- News or unfamiliar market conditions can push the price far outside the limits.
- Model files from before the Settings button was added cannot be loaded.