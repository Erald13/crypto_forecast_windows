"""
Per-candle 95% limits for the next 50 candles (HDBSCAN, HDBSCAN with DTW, kNN-DTW,
UCR Suite, Matrix Profile or FAISS+DTW).

The timeframe (4h, 1h or 15m) is chosen in Settings. forecast() returns columns
timestamp, lower (LCL), upper (UCL), with the summary values in .attrs. There is
no median or other central forecast.
"""
import numpy as np
import pandas as pd
import talib

from app import progress
from app.config import BAR_MINUTES, DEFAULT_TIMEFRAME, TIMEFRAMES
from app.data.cleaner import clean_ohlcv
from app.data.resampler import resample_ohlcv
from app.forecasting import elliott
from app.forecasting.features import (FEATURES, RECOMMENDED, RSI_CROSSES, build_features,
                                     normalize_features, rsi_crosses, sma_cross, ta_rsi)
from app.forecasting.cluster import HEAT_LEVELS, ClusterModel, evaluate
from app.forecasting.cluster_dtw import DtwClusterModel
from app.forecasting.cluster_corr import CorrClusterModel
from app.forecasting.corr_neighbours import FaissCorrModel, KnnCorrModel
from app.forecasting.faiss_dtw import FaissDtwModel
from app.forecasting.knn_dtw import KnnDtwModel
from app.forecasting.subsequence import MatrixProfileModel, UcrDtwModel

MODEL = "quantile"              # default output head
MODEL_NAMES = {"quantile": "Quantile", "gaussian": "Gaussian", "dtw_hdbscan": "HDBSCAN DTW", "corr_hdbscan": "HDBSCAN Corr", "knn_corr": "kNN-Corr", "faiss_corr": "FAISS+Corr",
               "knn_dtw": "kNN-DTW", "ucr_dtw": "UCR Suite", "matrix_profile": "Matrix Profile",
               "faiss_dtw": "FAISS+DTW"}
HDBSCAN_OUTPUTS = ("quantile", "gaussian")      # only the plain HDBSCAN outputs; DTW has its own name
# Models other than plain HDBSCAN: key -> (class, entry its saved state must have)
OTHER_MODELS = {"dtw_hdbscan": (DtwClusterModel, "bounds"),
                "corr_hdbscan": (CorrClusterModel, "bounds"),
                "knn_corr": (KnnCorrModel, "windows"), "faiss_corr": (FaissCorrModel, "windows"),
                "knn_dtw": (KnnDtwModel, "windows"), "ucr_dtw": (UcrDtwModel, "series"),
                "matrix_profile": (MatrixProfileModel, "series"),
                "faiss_dtw": (FaissDtwModel, "windows")}
MIN_DAYS = 200                  # shortest usable history, in days of candles
CHART_HISTORY_DAYS = 42         # how much history the chart shows
LEGACY_TIMEFRAME = "4h"         # models saved before timeframes existed were 4h


def timeframe_minutes(name):
    if name not in TIMEFRAMES:
        raise ValueError(f"Unknown timeframe '{name}'. Choose 4h, 1h or 15m.")
    return TIMEFRAMES[name]


def _with_defaults(cfg):
    """Settings saved before timeframes existed have no 'interval'; use the default."""
    return {"interval": DEFAULT_TIMEFRAME, **cfg, "features": normalize_features(cfg["features"])}


def _new_model(df, kind, cfg):
    """"quantile", "gaussian" and "dtw_hdbscan" use the HDBSCAN family; the other kinds are their own models."""
    return OTHER_MODELS.get(kind, (ClusterModel, None))[0](df, kind, cfg)


def _hours(minutes, bars):
    """Length of `bars` candles in hours."""
    return bars * minutes / 60


def _strongest_signal(model, fitted, t):
    """
    The target candle where up or down is most likely.
    Returns {index, prob, direction} or None if the model gives no per-candle curve.
    index is 0-based: index 0 is the first target candle.
    """
    try:
        up = np.asarray(model.up_curve(fitted, t), dtype=float)
    except Exception:
        return None
    if up.size == 0 or not np.all(np.isfinite(up)):
        return None
    confidence = np.maximum(up, 1.0 - up)          # the more likely of up or down, per candle
    i = int(np.argmax(confidence))
    return {"index": i,
            "prob": float(100.0 * confidence[i]),
            "direction": "up" if up[i] >= 0.5 else "down"}


class Forecaster:
    def __init__(self, model=MODEL):
        self.model = model           # a key of MODEL_NAMES

        self.trained = {}            # symbol -> checkpoint of the latest model
        self.cfg = {"seq": 100, "horizon": 50, "features": list(RECOMMENDED),
                    "interval": DEFAULT_TIMEFRAME}

    def _prepare(self, history, symbol, cfg):
        progress.report("preparing data")
        tf = cfg["interval"]
        minutes = timeframe_minutes(tf)
        clean = clean_ohlcv(history)
        if minutes != BAR_MINUTES:
            progress.report(f"building {tf} candles")
            clean = resample_ohlcv(clean, minutes, BAR_MINUTES)
        df = build_features(clean, cfg["features"], cfg.get("wave", 0),
                            (cfg.get("sma_fast", 9), cfg.get("sma_slow", 50)),
                            semi=cfg.get("sma_semi", 21))
        min_rows = MIN_DAYS * 24 * 60 // minutes
        if len(df) < min_rows:
            raise ValueError(f"{symbol}: need at least {min_rows} {tf} candles, got {len(df)}. "
                             "Choose an earlier 'From' date.")
        return df

    def _checkpoint(self, symbol, model, fitted, metrics, until, origin=None):
        self.trained[symbol] = {
            "symbol": origin or symbol,      # the coin the weights were trained on
            "output": model.output, "state": fitted.state_dict(),
            "metrics": metrics, "trained_until": until.isoformat(), "cfg": model.cfg}

    def forecast(self, history, symbol="ASSET"):
        cfg = _with_defaults(self.cfg)
        df = self._prepare(history, symbol, cfg)
        n = len(df)
        model = _new_model(df, self.model, cfg)
        metrics = evaluate(model, int(n * 0.70))
        progress.stage = "final model"
        final = model.fit(n - 1)
        self._checkpoint(symbol, model, final, metrics, df.index[-1])
        return self._result(history, symbol, df, model, final, metrics,
                            self._window_notes(model, n, cfg))

    def forecast_saved(self, history, symbol, saved, retrain=False):
        """Forecast with a saved model, optionally training it further first."""
        needed = OTHER_MODELS.get(saved.get("output"), (None, "bounds"))[1]
        if "cfg" not in saved or needed not in saved.get("state", {}):
            raise ValueError("This model is from an earlier version. Train and save it again.")

        origin = saved.get("symbol", symbol)
        if retrain and origin != symbol:
            raise ValueError(f"This model was trained on {origin}. Retrain it on {origin} data.")

        # A saved model always uses the timeframe it was trained on.
        cfg = {**saved["cfg"], "features": normalize_features(saved["cfg"]["features"]),
               "interval": saved["cfg"].get("interval", LEGACY_TIMEFRAME)}
        cfg["min_corr"] = self.cfg.get("min_corr", 0.8)     # the current Settings value applies
        if retrain:                                           # Retrain uses the stride set now
            cfg["stride"] = self.cfg.get("stride", 0)         # 0 = automatic
        df = self._prepare(history, symbol, cfg)
        n = len(df)
        model = _new_model(df, saved["output"], cfg)
        fitted = model.restore(saved["state"])
        metrics, until = saved["metrics"], pd.Timestamp(saved["trained_until"])
        notes = ["Test results are from an earlier version of this model."]

        current = _with_defaults(self.cfg)["interval"]
        if cfg["interval"] != current:
            notes.append(f"This model uses {cfg['interval']} candles. "
                         f"Settings say {current}; the model keeps its own timeframe.")

        if retrain:
            if df.index[-1] <= until:
                raise ValueError("No candles newer than this model's training data.")
            # Test the saved weights on candles they have never seen, before retraining
            first = max(int(df.index.searchsorted(until)), model.first)
            if first < n - model.horizon:
                metrics = evaluate(model, first, fitted)
                notes = ["Test results: saved model on new candles, before retraining."]
            fitted = model.retrain(n - 1, saved["state"])
            until = df.index[-1]
        if origin != symbol:
            notes.insert(0, f"Model and test results are from {origin}, not {symbol}.")
        self._checkpoint(symbol, model, fitted, metrics, until, origin)
        return self._result(history, symbol, df, model, fitted, metrics,
                            notes + self._window_notes(model, n, cfg))

    def _window_notes(self, model, n, cfg):
        """Warn when a manual stride gives more windows than the DTW/Corr HDBSCAN models handle well."""
        stride = cfg.get("stride")
        limit = {"dtw_hdbscan": 1500, "corr_hdbscan": 2500}.get(model.output)
        if not stride or limit is None:
            return []
        count = max(0, n - model.first - model.horizon) // stride + 1
        if count <= limit:
            return []
        return [f"Stride {stride} gives about {count:,} training windows. This model compares every pair, "
                "so it may be slow or use a lot of memory."]

    def _result(self, history, symbol, df, model, final, metrics, notes):
        n, kind = len(df), model.output
        tf = model.cfg["interval"]
        minutes = timeframe_minutes(tf)
        lcl, ucl = model.limits(final, n - 1)

        times = pd.date_range(df.index[-1], periods=model.horizon + 1, freq=f"{minutes}min")[1:]
        out = pd.DataFrame({"timestamp": times,
                            "lower": lcl, "upper": ucl})
        # Heatmap and median come only from a stored pattern. With no match, the band is the
        # general spread, so these are left out and the chart skips them.
        if model._match(final, n - 1) is not None:
            for level in HEAT_LEVELS:
                out[f"lo{level}"], out[f"hi{level}"] = model.limits(final, n - 1, coverage=level / 100)
            out["median"] = model.limits(final, n - 1, coverage=0.0)[0]
        p_up = [float(100 * p) for p in model.up_probability(final, n - 1)]
        signal = _strongest_signal(model, final, n - 1)
        if signal is not None:
            signal["hours"] = _hours(minutes, signal["index"] + 1)

        source = history.attrs.get("data_source", "unknown")
        stride = model.cfg.get("stride")
        stride_text = (f"Training windows every {stride} candles (Settings)."
                       if stride else "Training windows: automatic stride.")
        warnings = list(notes) + [stride_text, model.describe(final, n - 1)]
        if metrics["points"] < 90:
            warnings.append("Limits broke more often than planned in testing.")
        if source == "stale-cache":
            warnings.append("Showing cached data because the network is unavailable.")

        waves = []                  # (time, price, label) for the chart
        if "elliott" in model.cfg["features"]:
            lc = np.log(df["close"])
            vol = lc.diff().rolling(100, min_periods=50).std() + 1e-8
            _, pivots, labels = elliott.analyse(lc.to_numpy(), vol.to_numpy(),
                                                   model.cfg.get("wave", 0))
            waves = [(df.index[i], float(df["close"].iloc[i]), labels.get(i, "")) for i in pivots]
            if all(label.startswith("(") for label in labels.values()):    # only past ones
                warnings.append("No valid Elliott count now; showing the zigzag only.")

        marks = []                  # (time, price, +1 up / -1 down) for the chart
        sma = None                  # (fast, slow, fast values, slow values)
        if {"sma_cross_up", "sma_cross_down"} & set(model.cfg["features"]):
            fast, slow = model.cfg.get("sma_fast", 9), model.cfg.get("sma_slow", 50)
            shown = CHART_HISTORY_DAYS * 24 * 60 // minutes
            sma = (fast, slow) + tuple(df["close"].rolling(n).mean().iloc[-shown:].tolist()
                                       for n in (fast, slow))
            crosses = sma_cross(df["close"], fast, slow)[1]
            marks = [(t, float(df["close"][t]), int(v)) for t, v in crosses[crosses != 0].items()]

        rsi_marks = []              # (time, price, label) for the chart
        for key, (level, direction, text, _) in RSI_CROSSES.items():
            if key in model.cfg["features"]:
                crosses = rsi_crosses(df["close"], level)
                rsi_marks += [(t, float(df["close"][t]), text)
                              for t in crosses[crosses == direction].index]

        rsi_lines = None            # (RSI 14, SMA 14 of it) for the chart
        if {"rsi14", *RSI_CROSSES} & set(model.cfg["features"]):
            shown = CHART_HISTORY_DAYS * 24 * 60 // minutes
            rsi = ta_rsi(df["close"]).to_numpy()
            rsi_lines = (rsi[-shown:].tolist(),
                         talib.SMA(rsi, timeperiod=14)[-shown:].tolist())

        last = float(df["close"].iloc[-1])
        out.attrs = {
            "rsi": rsi_lines,
            "rsi_marks": sorted(rsi_marks),
            "waves": waves,
            "crosses": marks,
            "sma": sma,
            "model": f"HDBSCAN {MODEL_NAMES[kind]}" if kind in HDBSCAN_OUTPUTS else MODEL_NAMES[kind],
            "timeframe": tf,
            "p_up": p_up, "signal": signal, "horizon": model.horizon,
            "hours": _hours(minutes, model.horizon),
            "up_hours": [_hours(minutes, i + 1) for i in model.up_steps],
            "features": [FEATURES[k][0] for k in model.cfg["features"]],
            "symbol": symbol, "data_source": source, "last_price": last,
            "last_timestamp": df.index[-1], "lcl": float(lcl[-1]), "ucl": float(ucl[-1]),   # at the last candle
            "down_pct": (lcl[-1] / last - 1.0) * 100.0, "up_pct": (ucl[-1] / last - 1.0) * 100.0,
            "recent_series": pd.DataFrame({
                "timestamp": df.index[-CHART_HISTORY_DAYS * 24 * 60 // minutes:],
                "close": df["close"].to_numpy()[-CHART_HISTORY_DAYS * 24 * 60 // minutes:]}),
            "history_rows": n, "backtest": metrics, "warnings": warnings,
            "input_bars": model.seq,
            "stride": stride,
            "window_counts": getattr(model, "last_counts", None),
            "min_corr": model.cfg.get("min_corr", 0.8),
        }
        return out