<p align="center">
  <img src="icon.png" alt="Crypto Forecast icon" width="128">
</p>

# Crypto Forecast for Windows

A desktop app that estimates 95% price limits for Binance spot pairs. It finds repeated
price patterns with **HDBSCAN** clustering (`fast_hdbscan`). The defaults are **15m candles**, 100 input
candles and 50 target candles (12.5 hours). Built with Kivy, scikit-learn,
`fast_hdbscan` and TA-Lib, and packaged with cx_Freeze.

> Educational and statistical tool, not financial advice.

## Screenshot

<p align="center">
  <img src="screenshot.png" alt="LTC forecast with 95% limits, the likeliest-move line and its probability label" width="800">
</p>

A saved LTC forecast. Blue is the price before the forecast and white is
what happened afterwards. Pink and cyan are the fast and slow SMAs, with their crosses
labelled. Green lines are the 95% limits and the dashed line is the median.
The white dashed vertical line marks the candle where up or down is most likely, and its label
gives that probability. **Now** shows the latest price, not the price when the forecast was made.

## Requirements

- Windows, 64-bit
- Python 3.11 to run from source or build
- Internet connection to download market data. The app downloads from `data.binance.vision`, so that name must resolve.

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
2. Tap **Apply** to check and save the tickers and dates. Nothing is downloaded yet.
   Then tap **Forecast** (or **Refresh**) to download the data and fit the model.
   **Fetch data** downloads the data only, and **Train** then uses it without downloading again.
   Nothing is downloaded or trained until you ask.
3. Click a coin card for details, or **Expand** for the full chart.

The first training run after opening the app is slower, because `fast_hdbscan` is
compiled by `numba` at that point.

| Button | What it does |
|---|---|
| Fetch data | Downloads data for the typed tickers and dates, without fitting a model |
| Train | Tests and fits the model on the data in memory |
| Save data / Load data | Saves candles as a new file, or loads one from the list |
| Save forecast / Load forecast | Saves a forecast, or loads one and compares it with new prices |
| Save model / Load model | Saves fitted patterns; a saved model can **Forecast** or **Retrain** |
| Settings | Lengths, timeframe, HDBSCAN band method, wave length, SMA lengths and features |
| Model | Cycles HDBSCAN (default), HDBSCAN DTW, HDBSCAN Corr, kNN-DTW, UCR Suite, Matrix Profile, FAISS+DTW, kNN-Corr and FAISS+Corr |

Every saved list has a **Delete** button, which asks for confirmation.
Press Esc to go back; on the dashboard it closes the app.

### Likeliest-move line

The forecast chart draws a white dashed vertical line at the target candle where the
model gives the highest probability of a move, either up or down. The label beside it
reads, for example, `Probability (up): 70% at next 10 hours`. The label is green for up
and red for down.

The probability for each candle comes from the model's own quantile curve: the chance that the
price ends above the last close at that candle. For down, it is 100% minus that chance. The line
goes to the candle where whichever direction is more likely is strongest.

Forecasts saved before this feature was added have no likeliest-move data, so they show no line.
Refresh or retrain to get it.

## Settings

| Setting | Range | Default |
|---|---|---|
| Input length | 20 to 500 candles | 100 |
| Target length | 1 to 200 candles | 50 |
| Timeframe | 4h, 1h, 15m | 15m |
| Elliott wave length | 0 (automatic) or 2 to 500 candles | 0 |
| Fast SMA | 2 to 199 candles | 9 |
| Slow SMA | 3 to 200 candles, longer than fast | 50 |
| Semi-slow SMA | between fast and slow | 21 |
| Stride: candles between training windows | 0 (automatic: input length ÷ 2) or any whole number from 1 | 0 |
| Minimum occurrences to store a pattern | 3 or more | 10 |
| Occurrences for the pattern's own 95% bounds (also UCR Suite and Matrix Profile neighbours) | at least the minimum above | 40 |
| kNN-DTW neighbours | 1 or more | 40 |
| FAISS+DTW neighbours | 1 or more | 40 |
| Minimum correlation (kNN-Corr and FAISS+Corr only) | 0.5 to 0.99 | 0.8 |

The default history is 12 months. At least 200 days of usable candles are needed
(19,200 at 15m, 4,800 at 1h, 1,200 at 4h).

## Features

Close price is always an input.

- **Recommended (on by default):** RSI 14, relative volume, high-low range, taker buy ratio
- **Others:** volatility change, gap from EMA 50, MACD histogram, rate of change 9,
  Bollinger position, candle body, relative trade count, Elliott wave count, SMA crosses
  (fast/slow and fast/semi-slow), SMA values, RSI SMA crosses, zigzag distance from last pivot,
  zigzag last leg direction

The recommendations are starting points and have not been tested against each other.

**Elliott wave count** draws a zigzag labelled 0 to 5, then A to C. It uses a simplified
rule set: wave 2 does not pass the start of wave 1, wave 3 is not the shortest, and
wave 4 does not overlap wave 1. With no valid count, only the zigzag is shown.
A turning point appears only after it is confirmed.

**SMA cross** (fast/slow) draws the fast SMA (pink) and slow SMA (cyan), and labels each
cross.

### RSI

All RSI values come from TA-Lib (RSI 14 of the close price).

**RSI SMA crosses** follow the 14-candle SMA of RSI 14. Each one is a separate input:

| Input | The SMA of RSI |
|---|---|
| Up 50 / Down 50 | crosses the 50 line upwards / downwards |
| Up 80 / Down 80 | crosses into / out of the overbought area |
| Down 30 / Up 30 | crosses into / out of the oversold area |

An input is strongest on the crossing candle, fades afterwards, and drops to zero when
the same level is crossed the other way. Averaged RSI rarely reaches 80 or 30, so those
four signals are uncommon.

When **RSI 14** or any RSI SMA cross is selected, a panel under the price chart shows
RSI 14 (purple), its SMA 14 (orange) and lines at 30, 50 and 80. Selected crosses are
marked on both the price chart and the panel.

**Zigzag features** use the same pivots as the Elliott count, without the labels.
**Zigzag: distance from last pivot** is how far the close is from the most recent confirmed
pivot, in volatility units. **Zigzag: last leg direction** is +1 if the latest completed leg
went up and -1 if it went down. Each value uses only pivots confirmed by that candle.

## Model

Your Model button cycles through the models below. The first five are described above, and the DTW and correlation models are described in the next section. All of them look for past price behavior like the current one and set the 95% limits from what happened next. They differ in how they decide what counts as "like".

| Model | What it is | Looks at | Use it when you want |
|---|---|---|---|
| **HDBSCAN** (default) | Groups past windows into repeated patterns, then matches the latest window to a group | Price and features | Your baseline, and to see whether a recurring pattern is present |
| **kNN-DTW** | Picks the closest past windows using Dynamic Time Warping, which tolerates small timing shifts | Price and features | Similar cases even when no clear group exists |
| **UCR Suite** | A fast way to run DTW search over the window ending on every candle, skipping poor matches early | Price only | A thorough search for similar price shapes |
| **Matrix Profile** | Compares normalized shapes point by point, with no time shifting | Price only | A simple, direct shape match to compare against the DTW models |
| **FAISS+DTW** | FAISS shortlists candidates, then DTW re-ranks them | Price and features | A mix of fast filtering and DTW with your features |

### HDBSCAN

Each input window is averaged into 8 segments per feature, reduced to 10 dimensions
with PCA, and clustered with HDBSCAN (`min_cluster_size=3`, `min_samples=2`).
One window is taken every stride candles: by default half the input length, or the value set in
Settings. Short strides and long histories give many windows and take longer.
Occurrences closer than the longer of the input and target lengths count as one.

| Separate occurrences | Band |
|---|---|
| Under the minimum (10) | Pattern is not stored; the general spread is used |
| From the minimum up to the bounds size (10 to 39) | General spread, shifted and resized by direction agreement |
| Bounds size or more (40) | The pattern's own 95% range |

Below the bounds size, agreement on direction narrows the band (more for a closer
match) and disagreement widens it. A new window that matches no stored pattern gets the
general spread.

- **Quantile:** uses percentiles of past outcomes.
- **Gaussian:** uses the mean and standard deviation.

### Other models

- **kNN-DTW:** does not cluster. It compares the current window with past windows using
  Dynamic Time Warping and takes percentiles of what followed the nearest ones. It uses
  up to its own neighbour setting (default 40) of separate neighbours. With fewer than the minimum (10),
  it shows the general spread. The table above applies to Quantile and Gaussian only.

- **UCR Suite:** searches the window ending on every past candle for the closest shapes by
  DTW, using lower bounds and early abandoning to skip work. Close price only.
- **Matrix Profile:** the same search with z-normalised Euclidean distance (the distance
  profile of the latest window). Close price only.

- **FAISS+DTW:** FAISS shortlists up to 1,000 past windows by Euclidean distance, then DTW
  ranks the shortlist again. Uses the selected features.

Both thresholds are set in **Settings**; the defaults have not been tuned on test data.

## How the models compare past windows

A sample is one input window plus what happened in the target candles after it.

| | HDBSCAN | kNN-DTW | FAISS+DTW |
|---|---|---|---|
| Base step between windows (automatic) | input length / 2 | input length / 2 | input length / 2 |
| Cap on windows | none | 4,000 | 8,000 |
| Compared at forecast time | stored pattern centres | every sampled window, by DTW | all by FAISS, then the closest 1,000 by DTW |
| Stores patterns | yes | no | no |
| Used for the limits | the one matching pattern | nearest separate windows | nearest separate windows from the shortlist |

**Step.** Without a manual stride, kNN-DTW and FAISS+DTW use the larger of the base step and the
step needed to stay under the cap (usable candles divided by the cap, rounded up). With 100 input
candles and BTCUSDT 15m from 2018 to the end of 2026 (about 315,000 candles), the cap gives roughly
every 79 candles for kNN-DTW and every 40 for FAISS+DTW, so the cap sets the spacing there.
HDBSCAN uses its base step.

**Manual stride.** A stride typed in Settings replaces the automatic step, and it also replaces the
caps for the kNN and FAISS models. HDBSCAN DTW and HDBSCAN Corr build an N×N distance matrix, so a
small stride on a long history can be slow or use a lot of memory. The run notes warn when they
would use more than about 1,500 windows (DTW) or 2,500 (Corr).

**Separate windows.** Cases must be at least the longer of the input and target lengths apart.

**How many.** HDBSCAN stores a pattern seen at least 10 times, and uses the pattern's own
bounds from 40. kNN-DTW and FAISS+DTW each use up to their own neighbour setting (default 40).
If they find fewer than the minimum (default 10), they show the general spread.
The chosen neighbours count equally in the limits.
kNN-Corr and FAISS+Corr do not use the neighbour settings. They use every separate window at or above
`min_corr`.

**DTW** is not an input feature. It only measures how alike two windows are, allowing a small
time shift: 5 of 48 averaged steps, about 10 candles with 100 input candles.

**When HDBSCAN finds no match**, it shows the general spread and does not switch models.
You can select kNN-DTW or FAISS+DTW with **Model**, then tap **Train**, to get similar cases
without a clear group. These are the closest cases available, which may still not be very
similar, so check the test results before relying on them.

## Run notes

Each run shows what it used. The header reads, for example:

`Updated 15:41 · 1/1 loaded · Training windows every 90 candles (Settings). 6 windows selected`

- **Training windows every N candles (Settings)** is the stride used. It reads "automatic stride"
  when Settings is 0.
- **N windows selected** is the total of the kept windows across the loaded correlation models.
  It is not shown for the other models.

Each forecast card also shows a line for the correlation models, such as
`Corr >= 0.80: 412 of 9000 searched, 37 kept`. "Searched" is the number of windows compared, which
for FAISS+Corr is the top 1,000 candidates. "Kept" is the number left after the spacing rule, and
those are the windows that set the band.

## Testing and retraining

- **Train** tests the model on the last 30% of history, then fits a final model.
  It reports how many prices fell inside the limits (target 95%) and how often the
  direction was right.
- **Retrain** rebuilds the patterns from the loaded history. If there are enough new
  candles, the saved model is tested on them first.
- **Forecast** on a saved model keeps the settings it was trained with, including the stride.
  **Retrain** uses the stride set now in Settings; the other settings stay as saved.
- **Forecast** and **Retrain** use the candles in memory, and download only if there are
  none. **Forecast** can apply a model to another coin's data.
- Models are saved as `.json`. Older `.pt` models cannot be used; train them again.
- Train again any model that uses **RSI 14** and was saved before the change to TA-Lib.

## Project layout

```text
main.py                 app entry point
setup.py, build.bat     build scripts
app/data/               download, cleaning, resampling, saved files
app/forecasting/        features, Elliott waves, clustering, forecaster, saved models
app/ui/                 screens, components, styling
```

## Files and data

Settings (`prefs.json`), saved data and forecasts, models, the download cache, and `error.log`
are in `%APPDATA%\cryptoforecast`.

## Known limitations

- **Load forecast** on 1h or 4h compares against the wrong closes (the first 15 minutes
  of each candle), so its inside count and actual-price line are not reliable.
- Some labels in the app still say "4h" when another timeframe is selected.
- Patterns that repeat often enough to be stored can be rare, especially on 4h.
- **Train** reuses data in memory. After changing dates, use **Refresh**.
- Gaps in the candle data are not handled; rows on both sides are treated as consecutive.
- After **Load forecast**, the percentage range can be relative to the old price.
- A wide band can score well in testing without being useful.
- Long targets give few test windows, so their results are less reliable.
- Forecasts saved before the RSI panel was added show no panel.
- News or unfamiliar market conditions can push the price far outside the limits.
- FAISS+Corr ranks windows by correlation over the whole history, then keeps the top 1,000 before applying `min_corr`. It is exact search, so it is slower on long histories than kNN-Corr's shortlist would be on a very large index.
- The zigzag features repeat the Elliott pivot rule. If one changes, the other must change too.
- The likeliest-move line picks the strongest candle out of 50, so its probability is optimistic. A high number can be noise. The per-candle probabilities are not yet checked in testing; only the three candles used by the direction test are.
- The automatic stride is input length ÷ 2. If the target is longer than that, the outcomes used for
  the band overlap and the band is too narrow. In that case, set the stride to at least the target length.
- The run-note counts are shown for the correlation models only.
- If `data.binance.vision` cannot be reached, Refresh reports a network error and makes no new forecast.

## DTW and correlation models

These models use DTW or Pearson correlation instead of Euclidean distance. Each window is
averaged into 48 steps. DTW compares the raw values. Correlation standardises each channel
within the window, so level and size are ignored, and a small flat move and a large move with the
same shape count as the same pattern. Correlation r is turned into the distance sqrt(2 × (1 − r)),
which ranks windows the same way as the correlation itself.

- **HDBSCAN DTW** groups the windows with HDBSCAN on DTW distance. Each pattern is stored as its
  medoid (the real window closest on average to the others) and a DTW radius. A new window
  matches the nearest medoid whose radius covers it. The band logic is the same as HDBSCAN.
- **HDBSCAN Corr** groups the windows with HDBSCAN on correlation distance. Each cluster's centre
  is the average of its members' standardised windows, standardised again. A new window matches
  the cluster whose centre correlates best with it, if it lies within that cluster's radius (the
  largest correlation distance from a member to the centre). It does not use `min_corr`.
- **kNN-Corr** compares the current window with every stored window and uses all separate windows
  whose correlation is at least `min_corr`. The number of neighbours is not fixed. If fewer than
  the minimum occurrences (`min_occ`) remain, the general spread is used.
- **FAISS+Corr** retrieves by correlation directly. Each stored window is standardised into a
  profile and indexed with an exact inner-product index, which for standardised profiles ranks
  windows by correlation. The top 1,000 are kept, then filtered by `min_corr` with the same spacing
  rule as the other models.

**Minimum correlation** (`min_corr`) is set in Settings, from 0.5 to 0.99, default 0.8. It is used
only by kNN-Corr and FAISS+Corr. The DTW models use the neighbour counts (`knn_k`, `faiss_k`). The Corr models ignore them.

None of these models has been tuned on test data, so compare them with the others before
choosing one.

## Possible use: mean reversion (idea, not tested)

The limits can also be read as a mean-reversion idea. Quantile is the better base, because its
median and percentiles are less affected by large moves than Gaussian's mean and standard
deviation.

One possible rule:

- Only when a stored pattern matched with at least 40 occurrences (so the band comes from the
  pattern itself).
- If the close is below LCL, consider a long with the median as the target.
- If the close is above UCL, consider a short with the median as the target.

This is not implemented or backtested in the app, and it is not financial advice. Before using
it, test it properly:

- A close outside the band can be the start of a trend, not a reversal. Test the opposite rule
  too, where the breakout is followed.
- The **points** figure only measures how often price stayed inside the band. It is not a profit
  measure.
- Use only models trained on data before each test period. The final forecast is trained on all
  available data, so testing it on the same data gives misleading results.
- Include fees, spread and slippage. At 15m, the typical move back to the median can be smaller
  than the round-trip cost.
- Count independent trades, not candles. Consecutive candles often give the same signal.