"""Selectable input features. Each uses only past data and is roughly unit scale."""
import numpy as np
import pandas as pd

from app.forecasting import elliott

# key: (label, recommended). Close price is always an input, because it is the target.
FEATURES = {
    "rsi14": ("RSI 14", True), "volume": ("Relative volume", True),
    "range": ("High-low range", True), "taker": ("Taker buy ratio", True),
    "volatility": ("Volatility change", False), "ema_gap": ("Gap from EMA 50", False),
    "macd": ("MACD histogram", False), "roc9": ("Rate of change 9", False),
    "bollinger": ("Bollinger position", False), "body": ("Candle body", False),
    "trades": ("Relative trade count", False),
    "elliott": ("Elliott wave count", False),
    "sma_cross_up": ("SMA cross up, fast/slow", False),
    "sma_cross_down": ("SMA cross down, fast/slow", False),
    "sma_fast": ("SMA fast value", False), "sma_slow": ("SMA slow value", False),
    "sma_semi_up": ("SMA cross up, fast to semi-slow", False),
    "sma_semi_down": ("SMA cross down, fast to semi-slow", False),
}
RECOMMENDED = [k for k, (_, best) in FEATURES.items() if best]


# Older saved settings and models use one key per SMA cross; map them to the up and down keys.
LEGACY_FEATURES = {"sma_cross": ("sma_cross_up", "sma_cross_down"),
                   "sma_semi_cross": ("sma_semi_up", "sma_semi_down")}


def normalize_features(names):
    out = []
    for name in names:
        for key in LEGACY_FEATURES.get(name, (name,)):
            if key not in out:
                out.append(key)
    return out


def sma_cross(close, fast=9, slow=50):
    """
    (value, crosses) from a fast and a slow SMA.
    value    +1 or -1 for fast SMA above or below, up to +/-2 just after a cross
    crosses  +1 on the candle the fast SMA crosses up, -1 when it crosses down, else 0
    """
    gap = close.rolling(fast).mean() - close.rolling(slow).mean()
    side = np.sign(gap).replace(0, np.nan).ffill()
    crosses = (side.diff() / 2).fillna(0)
    age = crosses.groupby(crosses.ne(0).cumsum()).cumcount()
    fresh = np.exp(-age / 10).where(crosses.ne(0).cummax(), 0)
    return side * (1 + fresh), crosses


def cross_side(close, fast, slow, direction):
    """Freshness of the latest SMA cross when it had this direction (+1 up, -1 down), else 0."""
    _, crosses = sma_cross(close, fast, slow)
    age = crosses.groupby(crosses.ne(0).cumsum()).cumcount()
    fresh = np.exp(-age / 10).where(crosses.ne(0).cummax(), 0)
    last = crosses.where(crosses != 0).ffill().fillna(0)
    return fresh.where(last * direction > 0, 0)


def build_features(df, names, wave=0, sma=(9, 50), semi=21):
    """DataFrame of close plus the chosen features; warm-up rows are dropped."""
    names = normalize_features(names)
    close, lc = df["close"], np.log(df["close"])
    ret = lc.diff()
    vol = ret.rolling(100, min_periods=50).std() + 1e-8
    nan = pd.Series(np.nan, index=df.index)

    def relative(x):
        x = np.log1p(x)
        return x - x.rolling(50).mean()

    def rsi():
        wilder = dict(alpha=1 / 14, adjust=False, min_periods=14)
        up = ret.clip(lower=0).ewm(**wilder).mean()
        down = (-ret.clip(upper=0)).ewm(**wilder).mean()
        return (100 - 100 / (1 + up / down) - 50) / 25

    def macd():
        line = lc.ewm(span=12).mean() - lc.ewm(span=26).mean()
        return (line - line.ewm(span=9).mean()) / vol

    def sma_value(length):
        # Log of the SMA, compared with the average log close over 50 candles, in volatility units.
        avg = np.log(close.rolling(length).mean())
        return (avg - lc.rolling(50).mean()) / (vol * 5)

    def spread():
        x = np.log(df["high"] / df["low"])
        return x / (x.rolling(50).mean() + 1e-12) - 1

    make = {
        "sma_cross_up": lambda: cross_side(close, sma[0], sma[1], 1),
        "sma_cross_down": lambda: cross_side(close, sma[0], sma[1], -1),
        "sma_semi_up": lambda: cross_side(close, sma[0], semi, 1),
        "sma_semi_down": lambda: cross_side(close, sma[0], semi, -1),
        "sma_fast": lambda: sma_value(sma[0]),
        "sma_slow": lambda: sma_value(sma[1]),
        "elliott": lambda: pd.Series(elliott.analyse(lc.to_numpy(), vol.to_numpy(), wave)[0],
                                     index=df.index),
        "rsi14": rsi, "macd": macd, "range": spread,
        "volume": lambda: relative(df["volume"]),
        "taker": lambda: ((df.get("taker_buy_base", nan) / df["volume"] - 0.5) * 10).fillna(0),
        "volatility": lambda: np.log((ret.rolling(20).std() + 1e-8) / vol),
        "ema_gap": lambda: (lc - lc.ewm(span=50).mean()) / (vol * 5),
        "roc9": lambda: (lc - lc.shift(9)) / (vol * 3),
        "bollinger": lambda: (lc - lc.rolling(20).mean()) / (2 * lc.rolling(20).std() + 1e-8),
        "body": lambda: np.log(close / df["open"]) / vol,
        "trades": lambda: relative(df.get("trades", nan)).fillna(0),
    }
    out = pd.DataFrame({"close": close})
    for name in names:
        out[name] = make[name]().clip(-5, 5)
    return out.iloc[50:].dropna()