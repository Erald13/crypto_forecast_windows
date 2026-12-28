"""Selectable input features. Each uses only past data and is roughly unit scale."""
import numpy as np
import pandas as pd

# key: (label, recommended). Close price is always an input, because it is the target.
FEATURES = {
    "rsi14": ("RSI 14", True), "volume": ("Relative volume", True),
    "range": ("High-low range", True), "taker": ("Taker buy ratio", True),
    "volatility": ("Volatility change", False), "ema_gap": ("Gap from EMA 50", False),
    "macd": ("MACD histogram", False), "roc9": ("Rate of change 9", False),
    "bollinger": ("Bollinger position", False), "body": ("Candle body", False),
    "trades": ("Relative trade count", False),
}
RECOMMENDED = [k for k, (_, best) in FEATURES.items() if best]


def build_features(df, names):
    """DataFrame of close plus the chosen features; warm-up rows are dropped."""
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

    def spread():
        x = np.log(df["high"] / df["low"])
        return x / (x.rolling(50).mean() + 1e-12) - 1

    make = {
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