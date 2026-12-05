"""Causal feature construction. The same function is used offline (training/evaluation) and online
(streaming scorer), so train/serve parity holds by construction."""
from __future__ import annotations
import numpy as np
import pandas as pd

TEMPORAL_W = 5


def vec_from_history(hist: np.ndarray, mode: str, w: int) -> np.ndarray:
    """hist: (k, c) standardised rows, oldest first, last row = current reading (k <= w)."""
    cur = hist[-1]
    if mode == "point":
        return cur
    if mode == "temporal":  # current value + rolling mean/std + first difference (causal)
        k = len(hist)
        mean = hist.mean(axis=0)
        std = hist.std(axis=0, ddof=1) if k > 1 else np.ones_like(cur)
        diff = cur - hist[-2] if k > 1 else np.zeros_like(cur)
        return np.concatenate([cur, mean, std, diff])
    if mode == "window":  # last w rows flattened; start of the stream is padded with the first row
        if len(hist) < w:
            hist = np.vstack([np.repeat(hist[:1], w - len(hist), axis=0), hist])
        return hist.reshape(-1)
    raise ValueError(mode)


def history_len(mode: str, w: int) -> int:
    return 1 if mode == "point" else w


def build(Z: np.ndarray, machines: np.ndarray, mode: str, w: int) -> np.ndarray:
    """Offline feature matrix. Z must be time-ordered inside every machine."""
    out = []
    hl = history_len(mode, w)
    start = 0
    n = len(Z)
    for i in range(n):
        if i > 0 and machines[i] != machines[i - 1]:
            start = i
        lo = max(start, i - hl + 1)
        out.append(vec_from_history(Z[lo:i + 1], mode, w))
    return np.asarray(out)


def clean_history(y: np.ndarray, machines: np.ndarray, hl: int) -> np.ndarray:
    """True where the row and the previous hl-1 rows (same machine) are all normal."""
    s = pd.Series(y.astype(float))
    bad = s.groupby(machines).transform(lambda x: x.rolling(hl, min_periods=1).max())
    return (bad.values == 0)
