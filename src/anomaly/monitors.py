"""Slow-change monitors that complement the point-anomaly model.
Point models (Isolation Forest, Mahalanobis...) judge one reading at a time, so they miss small sustained
shifts, slow drift and stuck sensors. These two cheap statistical checks cover that gap."""
from __future__ import annotations
from collections import deque
import numpy as np


class SlowChangeMonitor:
    """CUSUM on winsorised z-scores (sustained mean shift / drift) + rolling-std floor (stuck sensor).
    Winsorising at +-clip means one huge spike cannot trip the CUSUM on its own - spikes are the
    point model's job."""

    def __init__(self, n_sensors: int, k: float = 0.5, h: float = 8.0, clip: float = 3.0,
                 std_window: int = 10, std_floor: float = 0.25):
        self.k, self.h, self.clip, self.floor = k, h, clip, std_floor
        self.sp = np.zeros(n_sensors); self.sn = np.zeros(n_sensors)
        self.buf = deque(maxlen=std_window)

    def update(self, z: np.ndarray, skip_cusum: bool = False) -> list[tuple[int, str]]:
        """skip_cusum=True for readings the point model already flagged, so spikes cannot pile up in the CUSUM."""
        reasons = []
        if not skip_cusum:
            zc = np.clip(z, -self.clip, self.clip)
            self.sp = np.maximum(0.0, self.sp + zc - self.k)
            self.sn = np.maximum(0.0, self.sn - zc - self.k)
        for i in np.where(self.sp > self.h)[0]:
            reasons.append((int(i), "sustained_increase")); self.sp[i] = 0.0
        for i in np.where(self.sn > self.h)[0]:
            reasons.append((int(i), "sustained_decrease")); self.sn[i] = 0.0
        self.buf.append(z.copy())
        if len(self.buf) == self.buf.maxlen:
            sd = np.std(np.asarray(self.buf), axis=0, ddof=1)
            for i in np.where(sd < self.floor)[0]:
                reasons.append((int(i), "stuck_sensor"))
        return reasons


def run_monitor(Z: np.ndarray, machines: np.ndarray, skip=None, **kw) -> np.ndarray:
    """Offline helper: boolean alarm per row (monitor state is reset at every machine boundary).
    skip: optional boolean array, rows already flagged by the point model."""
    out = np.zeros(len(Z), dtype=bool); mon = None
    for i in range(len(Z)):
        if i == 0 or machines[i] != machines[i - 1]:
            mon = SlowChangeMonitor(Z.shape[1], **kw)
        out[i] = bool(mon.update(Z[i], skip_cusum=bool(skip[i]) if skip is not None else False))
    return out
