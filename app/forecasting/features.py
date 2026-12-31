"""Selectable input features. Each uses only past data and is roughly unit scale."""
import numpy as np
import pandas as pd
import talib

from app.forecasting import elliott
from app.forecasting.zigzag import zigzag_state

# key: (label, recommended). Close price is always an input, because it is the target.
FEATURES = {
    "rsi14": ("RSI 14", True), "volume": ("Relative volume", True),
    "range": ("High-low range", True), "taker": ("Taker buy ratio", True),
    "volatility": ("Volatility change", False), "ema_gap": ("Gap from EMA 50", False),
    "macd": ("MACD histogram", False), "roc9": ("Rate of change 9", False),
    "bollinger": ("Bollinger position", False), "body": ("Candle body", False),
    "trades": ("Relative trade count", False),
    "elliott": ("Elliott wave count", False),
    "zigzag_pos": ("Zigzag: distance from last pivot", False),
    "zigzag_leg": ("Zigzag: last leg direction", False),
    "sma_cross_up": ("SMA cross up, fast/slow", False),
    "sma_cross_down": ("SMA cross down, fast/slow", False),
    "sma_fast": ("SMA fast value", False), "sma_slow": ("SMA slow value", False),
    "sma_semi_up": ("SMA cross up, fast to semi-slow", False),
    "sma_semi_down": ("SMA cross down, fast to semi-slow", False),
}
# Crosses of the 14-candle SMA of RSI 14. key: (level, direction, chart label, settings label)
RSI_CROSSES = {
    "rsi_up50": (50, 1, "RSI SMA up 50", "RSI SMA 14 crosses up 50"),
    "rsi_up80": (80, 1, "RSI SMA up 80", "RSI SMA 14 crosses up 80 (overbought)"),
    "rsi_down80": (80, -1, "RSI SMA down 80", "RSI SMA 14 crosses down 80"),
    "rsi_down50": (50, -1, "RSI SMA down 50", "RSI SMA 14 crosses down 50"),
    "rsi_down30": (30, -1, "RSI SMA down 30", "RSI SMA 14 crosses down 30 (oversold)"),
    "rsi_up30": (30, 1, "RSI SMA up 30", "RSI SMA 14 crosses up 30"),
}
FEATURES.update({key: (item[3], False) for key, item in RSI_CROSSES.items()})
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


def ta_rsi(close):
    """TA-Lib RSI 14 of the close, 0 to 100."""
    # RSI ignores scale. Rescaling stops TA-Lib treating moves in very cheap coins as zero.
    values = close.to_numpy(float)
    return pd.Series(talib.RSI(values / values[0] * 1000, timeperiod=14), index=close.index)


def rsi_crosses(close, level):
    """+1 on the candle the SMA 14 of RSI 14 crosses up through `level`, -1 crossing down, else 0."""
    rsi = pd.Series(talib.SMA(ta_rsi(close).to_numpy(), timeperiod=14), index=close.index)
    before = rsi.shift(1)
    crossed_up = (before <= level) & (rsi > level)
    crossed_down = (before >= level) & (rsi < level)
    return crossed_up.astype(int) - crossed_down.astype(int)


def rsi_cross_side(close, level, direction):
    """Freshness of the latest cross of `level` when it had this direction, else 0."""
    crosses = rsi_crosses(close, level)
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
        return (ta_rsi(close) - 50) / 25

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
    for key, (level, direction, _, _) in RSI_CROSSES.items():
        make[key] = lambda lv=level, d=direction: rsi_cross_side(close, lv, d)

    zz = {}                 # zigzag pivots, worked out once and shared by both zigzag features

    def zigzag():
        if not zz:
            zz["state"] = zigzag_state(lc.to_numpy(), vol.to_numpy(), wave)
        return zz["state"]

    make["zigzag_pos"] = lambda: pd.Series((lc.to_numpy() - zigzag()[0]) / (vol.to_numpy() * 5),
                                           index=df.index).fillna(0)
    make["zigzag_leg"] = lambda: pd.Series(np.sign(zigzag()[0] - zigzag()[1]),
                                           index=df.index).fillna(0)

    out = pd.DataFrame({"close": close})
    for name in names:
        out[name] = make[name]().clip(-5, 5)
    return out.iloc[50:].dropna()