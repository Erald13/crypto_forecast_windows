"""
Rule-based Elliott wave count on a volatility zigzag. Uses only past data.

With length = 0, a pivot is confirmed once price reverses from it by REVERSAL volatilities.
With length = N, it is confirmed once N candles pass without a new high (or low). The latest
pivots are then matched to an impulse (0-5), optionally followed by A-B-C.

Earlier counts that reached wave 3 keep their labels, written in brackets, e.g. "(3)".
"""
import numpy as np

REVERSAL = 3.0          # higher = fewer, larger waves
NAMES = ("0", "1", "2", "3", "4", "5", "A", "B", "C")
MIN_PAST = 4            # pivots an earlier count needs to stay labelled (4 = waves 0 to 3)


def _valid(prices):
    """Do these pivot prices (start first) obey the wave rules so far?"""
    sign = 1 if prices[1] > prices[0] else -1
    q = [sign * p for p in prices]
    n = len(q)
    checks = [q[1] > q[0], q[0] < q[2] < q[1]]
    if n > 3:
        checks.append(q[3] > q[1])
    if n > 4:
        checks.append(q[1] < q[4] < q[3])           # wave 4 stays out of wave 1
    if n > 5:
        w1, w3, w5 = q[1] - q[0], q[3] - q[2], q[5] - q[4]
        checks += [q[5] > q[3], not (w3 < w1 and w3 < w5)]      # wave 3 is never shortest
    if n > 6:
        checks.append(q[6] < q[5])                  # A
    if n > 7:
        checks.append(q[6] < q[7] < q[5])           # B
    if n > 8:
        checks.append(q[8] < q[6])                  # C
    return all(checks)


def _count(prices):
    """Number of latest pivots forming the longest valid count, or 0."""
    for n in range(min(len(prices), 9), 2, -1):
        if _valid(prices[-n:]):
            return n
    return 0


def _labels(pivots, count, past):
    """Current count as "0".."C", plus earlier counts in brackets that do not cross a newer one."""
    first = len(pivots) - count             # first pivot of the newest count kept so far
    labels = {pivots[first + j]: NAMES[j] for j in range(count)}
    for start, n in reversed(past):
        if start + n - 1 <= first:          # may share only its last pivot with a newer count
            for j in range(n):
                labels.setdefault(pivots[start + j], f"({NAMES[j]})")
            first = start
    return labels


def analyse(log_close, vol, length=0):
    """
    Returns (code, pivots, labels).
    code    per candle: 0 = no count, else signed by impulse direction, size = stage
    pivots  candle numbers of confirmed pivots
    labels  {candle number: "0".."5", "A".."C"} for the latest count,
            and "(0)".."(C)" for earlier ones
    """
    code = np.zeros(len(log_close))
    pivots, prices = [], []
    trend, high, low, value, count = 0, 0, 0, 0.0, 0
    past = []                       # (first pivot index, pivots) of counts that have ended
    for i, price in enumerate(log_close):
        if price > log_close[high]:
            high = i
        if price < log_close[low]:
            low = i
        move = REVERSAL * vol[i] if np.isfinite(vol[i]) else np.inf
        pivot = None
        if length:
            down, up = i - high >= length, i - low >= length
        else:
            down, up = log_close[high] - price > move, price - log_close[low] > move
        if trend >= 0 and down:                                 # turned down
            pivot, trend = high, -1
            low = high + 1 + int(np.argmin(log_close[high + 1:i + 1]))
        elif trend <= 0 and up:                                 # turned up
            pivot, trend = low, 1
            high = low + 1 + int(np.argmax(log_close[low + 1:i + 1]))
        if pivot is not None:
            pivots.append(pivot)
            prices.append(log_close[pivot])
            previous, count = count, _count(prices)
            # The earlier count ended if the new one does not start at the same pivot.
            start = len(pivots) - 1 - previous          # where the earlier count began
            if previous >= MIN_PAST and (not count or len(pivots) - count != start):
                past.append((start, previous))
            value = 0.0
            if count and count < 9:
                value = (1 if prices[-count + 1] > prices[-count] else -1) * count / 4
        code[i] = value
    return code, pivots, _labels(pivots, count, past)