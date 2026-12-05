"""Framework-free service core: used by the FastAPI app, the Azure Function and the tests."""
from __future__ import annotations
import threading
from datetime import datetime, timezone
from . import streaming as ST, store as SS


class AnomalyService:
    def __init__(self, bundle_path: str, db_path: str = ":memory:", cooldown_s: int = 300, notifiers=None):
        self.bundle = ST.load_bundle(bundle_path)
        self.scorer = ST.StreamScorer(self.bundle)
        self.store = SS.SQLiteStore(db_path, check_same_thread=False)
        self.store.register_model(self.bundle["name"], self.bundle["version"], bundle_path, self.bundle["threshold"])
        self.alerts = ST.AlertManager(cooldown_s=cooldown_s, notifiers=notifiers or [], store=self.store)
        self.lock = threading.Lock()

    def score(self, device_id: str, reading: dict, ts: datetime | None = None) -> dict:
        ts = ts or datetime.now(timezone.utc).replace(tzinfo=None)
        with self.lock:
            pred = self.scorer.score(device_id, ts, reading)      # raises InvalidReading -> HTTP 422 in the API
            pid = self.store.insert_prediction(pred)
            alert = self.alerts.handle(pred, pid)
            self.store.db.commit()
        return dict(device_id=device_id, timestamp=ts.isoformat(), score=pred["score"], threshold=pred["threshold"],
                    is_anomaly=pred["is_anomaly"], kind=pred["kind"], main_sensor=pred["main_sensor"],
                    latency_ms=pred["latency_ms"], model=f"{self.bundle['name']}:{self.bundle['version']}",
                    alert=None if alert is None else dict(id=alert["alert_id"], severity=alert["severity"],
                                                         summary=alert["summary"], notified=alert["notified"]))

    def open_alerts(self, limit: int = 50):
        return self.store.q("SELECT * FROM v_open_alerts ORDER BY created_at DESC LIMIT ?", (limit,))

    def act(self, alert_id: int, action: str, note: str = ""):
        if action not in ("acknowledge", "resolve", "false_alarm", "escalate", "note"):
            raise ValueError(f"unknown action '{action}'")
        with self.lock:
            self.store.act(alert_id, action, note); self.store.db.commit()
