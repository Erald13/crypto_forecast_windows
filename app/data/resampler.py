"""
Build coarser candles (1h, 4h) from finer ones (15m).

Bins start at UTC midnight, the same as Binance's own 1h and 4h candles. A bin is
kept only when every fine candle in it is present, so a gap never produces a
fabricated price. That also drops the partial bin at the end of the data.
"""
import pandas as pd


def _sum(values):
    """Sum that stays NaN when every value is unknown."""
    return values.sum(min_count=1)


AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "quote_volume": _sum,
    "trades": _sum,
    "taker_buy_base": _sum,
    "taker_buy_quote": _sum,
}


def resample_ohlcv(df, minutes, base_minutes):
    """Aggregate candles of `base_minutes` to `minutes`. Input needs a DatetimeIndex."""
    if minutes % base_minutes:
        raise ValueError(f"{minutes} minutes is not a multiple of {base_minutes}")
    if minutes == base_minutes:
        return df
    if df is None or len(df) == 0:
        return df

    per_bin = minutes // base_minutes
    grouped = df.resample(f"{minutes}min", label="left", closed="left")
    agg = {k: v for k, v in AGG.items() if k in df.columns}
    out = grouped.agg(agg)
    counts = grouped["close"].count()
    out = out[counts == per_bin]                 # complete bins only
    return out.astype(float)