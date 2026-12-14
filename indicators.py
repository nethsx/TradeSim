"""
indicators.py - Chart technical indicators: moving averages and Wilder RSI.
All functions take a pandas Series of closing prices and return an aligned Series.
"""

import numpy as np
import pandas as pd


def sma(close, window):
    """Simple moving average of the last `window` closes."""
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1.")
    return close.rolling(w).mean()


def ema(close, window):
    """Exponential moving average with `span=window`."""
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1.")
    return close.ewm(span=w, min_periods=w, adjust=False).mean()


def rsi(close, window=14):
    """
    Wilder Relative Strength Index (0 to 100) with proper `window` warm-up period.

    Conventions after warm-up (`min_periods=window` price changes):
    - Both avg_gain == 0 and avg_loss == 0 (flat series) -> 50.0 (neutral)
    - avg_loss == 0 and avg_gain > 0 (pure rise) -> 100.0
    - avg_gain == 0 and avg_loss > 0 (pure decline) -> 0.0
    """
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1.")

    series = pd.Series(close, index=close.index, dtype=float)
    change = series.diff()
    gain = change.clip(lower=0.0)
    loss = (-change.clip(upper=0.0))

    avg_gain = gain.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()

    out = pd.Series(np.nan, index=series.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_pos = valid & (avg_gain > 0.0) & (avg_loss > 0.0)
    only_gain = valid & (avg_gain > 0.0) & (avg_loss == 0.0)
    only_loss = valid & (avg_gain == 0.0) & (avg_loss > 0.0)
    flat = valid & (avg_gain == 0.0) & (avg_loss == 0.0)

    rs = avg_gain[both_pos] / avg_loss[both_pos]
    out.loc[both_pos] = 100.0 - 100.0 / (1.0 + rs)
    out.loc[only_gain] = 100.0
    out.loc[only_loss] = 0.0
    out.loc[flat] = 50.0
    return out
