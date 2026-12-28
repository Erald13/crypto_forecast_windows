"""
Per-candle 95% limits for the next 50 x 4h candles (PatchTST).

forecast() returns columns timestamp, lower (LCL), upper (UCL), with the summary
values in .attrs. There is no median or other central forecast.
"""
import pandas as pd

from app import progress
from app.data.cleaner import clean_ohlcv
from app.forecasting.features import FEATURES, RECOMMENDED, build_features
from app.forecasting.patchtst import HEAT_LEVELS, PatchTSTModel, evaluate

MODEL = "quantile"              # default output head
MODEL_NAMES = {"quantile": "Quantile", "gaussian": "Gaussian"}
MIN_ROWS = 3000                 # about 500 days of 4h candles
CHART_HISTORY_BARS = 1500


class Forecaster:
    def __init__(self, model=MODEL):
        self.model = model           # "quantile" or "gaussian"

        self.trained = {}            # symbol -> checkpoint of the latest model
        self.cfg = {"seq": 100, "horizon": 50, "features": list(RECOMMENDED)}

    def _prepare(self, history, symbol, cfg):
        progress.report("preparing data")
        df = build_features(clean_ohlcv(history), cfg["features"])
        if len(df) < MIN_ROWS:
            raise ValueError(f"{symbol}: need at least {MIN_ROWS} 4h candles, got {len(df)}. "
                             "Choose an earlier 'From' date.")
        return df

    def _checkpoint(self, symbol, model, fitted, metrics, until):
        self.trained[symbol] = {
            "symbol": symbol, "output": model.output, "state": fitted.state_dict(),
            "metrics": metrics, "trained_until": until.isoformat(), "cfg": model.cfg}

    def forecast(self, history, symbol="ASSET"):
        cfg = dict(self.cfg)
        df = self._prepare(history, symbol, cfg)
        n = len(df)
        model = PatchTSTModel(df, self.model, cfg)
        metrics = evaluate(model, int(n * 0.70))
        progress.stage = "final model"
        final = model.fit(n - 1)
        self._checkpoint(symbol, model, final, metrics, df.index[-1])
        return self._result(history, symbol, df, model, final, metrics, [])

    def forecast_saved(self, history, symbol, saved, retrain=False):
        """Forecast with a saved model, optionally training it further first."""
        if "cfg" not in saved:
            raise ValueError("This model is from an earlier version. Train and save it again.")
        df = self._prepare(history, symbol, saved["cfg"])
        n = len(df)
        model = PatchTSTModel(df, saved["output"], saved["cfg"])
        fitted = model.restore(saved["state"])
        metrics, until = saved["metrics"], pd.Timestamp(saved["trained_until"])
        notes = ["Test results are from an earlier version of this model."]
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
        self._checkpoint(symbol, model, fitted, metrics, until)
        return self._result(history, symbol, df, model, fitted, metrics, notes)

    def _result(self, history, symbol, df, model, final, metrics, notes):
        n, kind = len(df), model.output
        lcl, ucl = model.limits(final, n - 1)

        times = pd.date_range(df.index[-1], periods=model.horizon + 1, freq="4h")[1:]
        out = pd.DataFrame({"timestamp": times,
                            "lower": lcl, "upper": ucl})
        for level in HEAT_LEVELS:
            out[f"lo{level}"], out[f"hi{level}"] = model.limits(final, n - 1, coverage=level / 100)

        out["median"] = model.limits(final, n - 1, coverage=0.0)[0]
        p_up = [float(100 * p) for p in model.up_probability(final, n - 1)]

        source = history.attrs.get("data_source", "unknown")
        warnings = list(notes)
        if metrics["points"] < 90:
            warnings.append("Limits broke more often than planned in testing.")
        if source == "stale-cache":
            warnings.append("Showing cached data because the network is unavailable.")

        last = float(df["close"].iloc[-1])
        out.attrs = {
            "model": f"PatchTST {MODEL_NAMES[kind]}",
            "p_up": p_up, "horizon": model.horizon, "hours": 4 * model.horizon,
            "up_hours": [4 * (i + 1) for i in model.up_steps],
            "features": [FEATURES[k][0] for k in model.cfg["features"]],
            "symbol": symbol, "data_source": source, "last_price": last,
            "last_timestamp": df.index[-1], "lcl": float(lcl[-1]), "ucl": float(ucl[-1]),   # at the last candle
            "down_pct": (lcl[-1] / last - 1.0) * 100.0, "up_pct": (ucl[-1] / last - 1.0) * 100.0,
            "recent_series": pd.DataFrame({
                "timestamp": df.index[-CHART_HISTORY_BARS:],
                "close": df["close"].to_numpy()[-CHART_HISTORY_BARS:]}),
            "history_rows": n, "backtest": metrics, "warnings": warnings,
        }
        return out