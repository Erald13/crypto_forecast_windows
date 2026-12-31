"""Save and load candle data and forecasts in the app's private folder."""
import datetime
import os
import pickle

import pandas as pd

from app.config import INTERVAL


def _new_path(folder, symbol, kind):
    """A new timestamped file, so earlier saves are kept."""
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join(folder, f"{symbol}_{INTERVAL}_{stamp}_{kind}")


def list_saved(folder, ending):
    """Save files for the current interval with this ending ("data.csv" or "forecast.pkl"), newest first."""
    if not os.path.isdir(folder):
        return []
    tag = f"_{INTERVAL}_"
    names = [n for n in os.listdir(folder) if tag in n and n.endswith(ending)]
    return sorted(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)), reverse=True)


def delete_file(folder, name):
    os.remove(os.path.join(folder, os.path.basename(name)))


def save_data(folder, symbol, history):
    path = _new_path(folder, symbol, "data.csv")
    history.to_csv(path + ".tmp", index_label="time")
    os.replace(path + ".tmp", path)


def load_data(folder, name):
    df = pd.read_csv(os.path.join(folder, name), index_col="time", parse_dates=True)
    df.attrs = {"symbol": name.split("_")[0], "data_source": "saved-data"}
    return df


def save_forecast(folder, symbol, forecast):
    path = _new_path(folder, symbol, "forecast.pkl")
    with open(path + ".tmp", "wb") as fh:
        pickle.dump({"frame": pd.DataFrame(forecast.to_dict("list")),
                     "attrs": dict(forecast.attrs)}, fh)
    os.replace(path + ".tmp", path)


def load_forecast(folder, name):
    """Only reads files this app wrote. Do not load a pickle from anyone else."""
    with open(os.path.join(folder, name), "rb") as fh:
        saved = pickle.load(fh)
    out = saved["frame"]
    out.attrs = saved["attrs"]
    return out


def describe_forecast(folder, name):
    """'Model: kNN-DTW · 15m candles' for a saved forecast, for the list."""
    try:
        attrs = load_forecast(folder, name).attrs
    except Exception:                       # damaged file: it can still be deleted
        return "Model: unknown (file could not be read)"
    text = f"Model: {attrs.get('model', 'unknown')}"
    if attrs.get("timeframe"):
        text += f" · {attrs['timeframe']} candles"
    return text


def compare(forecast, history):
    """Add the closes that arrived after a saved forecast. The limits do not change."""
    times = pd.DatetimeIndex(forecast["timestamp"])
    new = history["close"].reindex(times)
    known = new.notna().to_numpy()
    attrs = dict(forecast.attrs)
    origin_close = float(attrs["recent_series"]["close"].iloc[-1])
    count = int(known.sum())
    note = "Saved forecast: no new candles yet."
    attrs["actual"] = []
    if count:
        end = int(known.nonzero()[0][-1]) + 1
        attrs["actual"] = new.iloc[:end].ffill().fillna(origin_close).tolist()
        inside = (known & (new.to_numpy() >= forecast["lower"].to_numpy())
                  & (new.to_numpy() <= forecast["upper"].to_numpy()))
        note = f"Saved forecast: {int(inside.sum())}/{count} new candles inside."
    attrs["last_price"] = float(history["close"].iloc[-1])
    attrs["last_timestamp"] = history.index[-1]
    old = [w for w in attrs.get("warnings", []) if not w.startswith("Saved forecast")]
    attrs["warnings"] = [note] + old
    out = forecast.copy()
    out.attrs = attrs
    return out