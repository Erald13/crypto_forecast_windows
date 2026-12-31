"""
Zigzag pivots as per-candle values, for the zigzag features.

The pivot rule is the same as in elliott.analyse: a pivot is confirmed only after price has
reversed by REVERSAL volatilities (length 0), or after `length` candles without a new high or
low. Each candle only uses pivots confirmed on or before that candle, so nothing is looked ahead.
"""
import numpy as np

from app.forecasting.elliott import REVERSAL


def zigzag_state(log_close, vol, length=0):
    """
    For each candle, returns two arrays:
      last    log price of the latest pivot confirmed by that candle (NaN before the first)
      before  log price of the pivot confirmed before that one (NaN before the second)
    """
    n = len(log_close)
    last = np.full(n, np.nan)
    before = np.full(n, np.nan)
    pivots = []
    trend, high, low = 0, 0, 0
    for i, price in enumerate(log_close):
        if price > log_close[high]:
            high = i
        if price < log_close[low]:
            low = i
        move = REVERSAL * vol[i] if np.isfinite(vol[i]) else np.inf
        if length:
            down, up = i - high >= length, i - low >= length
        else:
            down, up = log_close[high] - price > move, price - log_close[low] > move
        pivot = None
        if trend >= 0 and down:
            pivot, trend = high, -1
            low = high + 1 + int(np.argmin(log_close[high + 1:i + 1]))
        elif trend <= 0 and up:
            pivot, trend = low, 1
            high = low + 1 + int(np.argmax(log_close[low + 1:i + 1]))
        if pivot is not None:
            pivots.append(pivot)
        if pivots:
            last[i] = log_close[pivots[-1]]
        if len(pivots) > 1:
            before[i] = log_close[pivots[-2]]
    return last, before