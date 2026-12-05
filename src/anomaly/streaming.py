"""Online scoring and alerting: the code that would run inside the Azure Function / FastAPI service."""
from __future__ import annotations
import json, time, math
from collections import deque
from datetime import datetime, timezone
import numpy as np
import joblib
from . import data as D, features as F, metrics as K
from .models import Mahalanobis
from .monitors import SlowChangeMonitor

SENSOR_LIMITS = {  # [Assumption] physical plausibility limits for input validation; confirm with datasheets
    "vibration": (0.0, 20.0), "acoustic": (0.0, 20.0), "temperature": (-40.0, 250.0), "current": (0.0, 200.0)}


def make_bundle(df, train_mask, version="v1", quantile=0.999) -> dict:
    """Fit the production detector on normal training rows and package everything the service needs."""
    from scipy.stats import chi2
    y = df["label"].values
    scaler = D.MachineScaler(D.SENSORS).fit(df[np.asarray(train_mask) & (y == 0)])
    Z = scaler.transform(df)
    model = Mahalanobis().fit(Z[np.asarray(train_mask) & (y == 0)])
    return dict(name="mahalanobis+slow_monitor", version=version, cols=D.SENSORS, mode="point", window=1,
                scaler=scaler, model=model, threshold=float(np.sqrt(chi2.ppf(quantile, len(D.SENSORS)))),
                threshold_rule=f"sqrt(chi2.ppf({quantile}, 4)) on standardised sensors (label-free)",
                limits=SENSOR_LIMITS, trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                monitor=dict(k=0.5, h=8.0, clip=3.0, std_window=10, std_floor=0.25))


def save_bundle(bundle, path): joblib.dump(bundle, path)
def load_bundle(path): return joblib.load(path)


class InvalidReading(ValueError):
    pass


class StreamScorer:
    """Stateful per-device scorer (keeps the short history that temporal features / the monitor need)."""

    def __init__(self, bundle: dict, model=None):
        self.b = bundle
        self.model = model or bundle["model"]
        self.cols = bundle["cols"]
        self.hl = F.history_len(bundle["mode"], bundle["window"])
        self.hist: dict[str, deque] = {}
        self.mon: dict[str, SlowChangeMonitor] = {}

    def _stats(self, device_id):
        st = self.b["scaler"].stats
        return st.get(device_id, st["*"])

    def validate(self, reading: dict) -> np.ndarray:
        x = []
        for c in self.cols:
            if c not in reading or reading[c] is None:
                raise InvalidReading(f"missing field '{c}'")
            v = float(reading[c])
            lo, hi = self.b["limits"][c]
            if not math.isfinite(v) or not (lo <= v <= hi):
                raise InvalidReading(f"'{c}'={v} outside valid range [{lo}, {hi}]")
            x.append(v)
        return np.asarray(x)

    def score(self, device_id: str, ts: datetime, reading: dict) -> dict:
        t0 = time.perf_counter()
        x = self.validate(reading)
        mu, sd = self._stats(device_id)
        z = (x - mu) / sd
        h = self.hist.setdefault(device_id, deque(maxlen=self.hl)); h.append(z)
        feat = F.vec_from_history(np.asarray(h), self.b["mode"], self.b["window"])
        t1 = time.perf_counter()
        score = float(self.model.score(feat[None, :])[0])
        t2 = time.perf_counter()
        mon = self.mon.setdefault(device_id, SlowChangeMonitor(len(self.cols), **self.b["monitor"]))
        thr = self.b["threshold"]
        point = score >= thr
        slow = mon.update(z, skip_cusum=point)
        main = int(np.argmax(np.abs(z)))
        if slow and not point:
            main = slow[0][0]
        kind = "point" if point else (slow[0][1] if slow else "normal")
        return dict(device_id=device_id, ts=ts, score=score, threshold=thr, score_ratio=score / thr,
                    is_anomaly=bool(point or slow), kind=kind, main_sensor=self.cols[main], z=z.tolist(),
                    reading=dict(zip(self.cols, x.tolist())),
                    latency_ms=(t2 - t0 + (time.perf_counter() - t2) * 0) * 1000.0, model_ms=(t2 - t1) * 1000.0)


class CollectorNotifier:
    """Keeps notifications in memory (tests / demo). Replace with Webhook/Email/Telegram in production."""
    def __init__(self): self.sent = []
    def send(self, alert): self.sent.append(alert)


class WebhookNotifier:
    """POSTs the alert as JSON. Not executed in the build environment (no outbound network)."""
    def __init__(self, url, timeout=5): self.url, self.timeout = url, timeout
    def send(self, alert):
        import urllib.request
        body = json.dumps({k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in alert.items()}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=self.timeout)


class AlertManager:
    """Turns anomalous predictions into alerts. Every anomaly is recorded (audit trail); the cooldown only
    limits how often a device sends notifications, so a burst becomes one message instead of many."""

    def __init__(self, cooldown_s=300, critical_ratio=1.5, notifiers=None, store=None):
        self.cooldown_s, self.critical_ratio = cooldown_s, critical_ratio
        self.notifiers = notifiers or []; self.store = store
        self.last_sent: dict[str, datetime] = {}
        self.n_alerts = self.n_notified = self.n_suppressed = 0

    def severity(self, pred):
        if pred["kind"] != "point":
            return "warning"
        return "critical" if pred["score_ratio"] >= self.critical_ratio else "warning"

    @staticmethod
    def summary(pred):
        z = pred["z"][pred_cols_index(pred)]
        if pred["kind"] == "point":
            return (f"{pred['main_sensor']} {'high' if z > 0 else 'low'} ({z:+.1f} SD from normal), "
                    f"score {pred['score']:.2f} vs threshold {pred['threshold']:.2f}")
        return f"{pred['main_sensor']}: {pred['kind'].replace('_', ' ')}"

    def handle(self, pred: dict, prediction_id: int | None = None):
        if not pred["is_anomaly"]:
            return None
        alert = dict(device_id=pred["device_id"], ts=pred["ts"], severity=self.severity(pred),
                     kind=pred["kind"], main_sensor=pred["main_sensor"], score=pred["score"],
                     threshold=pred["threshold"], summary=self.summary(pred), prediction_id=prediction_id)
        last = self.last_sent.get(pred["device_id"])
        notify = last is None or (pred["ts"] - last).total_seconds() >= self.cooldown_s
        alert["notified"] = notify
        self.n_alerts += 1
        if notify:
            self.last_sent[pred["device_id"]] = pred["ts"]; self.n_notified += 1
            for n in self.notifiers: n.send(alert)
        else:
            self.n_suppressed += 1
        if self.store is not None:
            alert["alert_id"] = self.store.insert_alert(alert)
        return alert


def pred_cols_index(pred):
    return list(pred["reading"].keys()).index(pred["main_sensor"])
