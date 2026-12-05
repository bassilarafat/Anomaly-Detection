"""FastAPI wrapper (run: uvicorn anomaly.api:app --port 8000 with MODEL_PATH set).
NOTE: written against the FastAPI/pydantic v2 API but NOT executed in the build environment (fastapi was not
installed and there was no network). All logic lives in service.AnomalyService, which is unit-tested."""
import os
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .service import AnomalyService
from .streaming import InvalidReading

app = FastAPI(title="IoT Anomaly Detection API", version="1.0")
_service: Optional[AnomalyService] = None


def svc() -> AnomalyService:
    global _service
    if _service is None:
        _service = AnomalyService(os.getenv("MODEL_PATH", "models/anomaly_bundle_v1.joblib"),
                                  os.getenv("DB_PATH", "anomaly.db"), int(os.getenv("COOLDOWN_S", "300")))
    return _service


class Reading(BaseModel):
    device_id: str
    timestamp: Optional[datetime] = None
    vibration: float
    acoustic: float
    temperature: float
    current: float


class Action(BaseModel):
    action: str
    note: str = ""


@app.get("/health")
def health():
    s = svc(); return {"status": "ok", "model": f"{s.bundle['name']}:{s.bundle['version']}", "threshold": s.bundle["threshold"]}


@app.post("/score")
def score(r: Reading):
    try:
        return svc().score(r.device_id, r.model_dump(exclude={"device_id", "timestamp"}), r.timestamp)
    except InvalidReading as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/alerts")
def alerts(limit: int = 50):
    return svc().open_alerts(limit)


@app.post("/alerts/{alert_id}/action")
def act(alert_id: int, a: Action):
    try:
        svc().act(alert_id, a.action, a.note); return {"ok": True}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
