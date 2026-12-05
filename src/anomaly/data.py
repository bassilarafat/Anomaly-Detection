"""Loading, time-ordered splitting and per-machine scaling."""
from __future__ import annotations
import numpy as np
import pandas as pd

SENSORS = ["vibration", "acoustic", "temperature", "current"]
IMFS = ["IMF_1", "IMF_2", "IMF_3"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    df["t"] = df.groupby("machine_id").cumcount()
    return df


def time_split(df: pd.DataFrame, train: float = 0.70, val: float = 0.15) -> pd.DataFrame:
    """Time-ordered split inside every machine: first 70% train, next 15% val, last 15% test."""
    out = df.copy()
    n = out.groupby("machine_id")["t"].transform("count")
    pos = out["t"] / n
    out["split"] = np.where(pos < train, "train", np.where(pos < train + val, "val", "test"))
    return out


class MachineScaler:
    """z-score each column with the statistics of the machine's own *normal* training rows.
    Machines that were not seen at fit time (new machine) fall back to the pooled statistics."""

    def __init__(self, cols):
        self.cols = list(cols)
        self.stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, df_normal: pd.DataFrame) -> "MachineScaler":
        for m, g in df_normal.groupby("machine_id"):
            self.stats[m] = (g[self.cols].mean().values, g[self.cols].std(ddof=1).values)
        self.stats["*"] = (df_normal[self.cols].mean().values, df_normal[self.cols].std(ddof=1).values)
        return self

    def transform(self, df: pd.DataFrame, pooled: bool = False) -> np.ndarray:
        Z = np.empty((len(df), len(self.cols)))
        mach = df["machine_id"].values
        X = df[self.cols].values
        for m in np.unique(mach):
            idx = mach == m
            mu, sd = self.stats["*"] if (pooled or m not in self.stats) else self.stats[m]
            Z[idx] = (X[idx] - mu) / sd
        return Z
