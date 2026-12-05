"""SQLite store: a local, runnable subset of docs/database/schema.sql (PostgreSQL) from the DB design."""
from __future__ import annotations
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS devices(device_id TEXT PRIMARY KEY, device_type TEXT NOT NULL DEFAULT 'machine',
    status TEXT NOT NULL DEFAULT 'active', last_seen_at TEXT);
CREATE TABLE IF NOT EXISTS readings(device_id TEXT NOT NULL, ts TEXT NOT NULL, temperature REAL, vibration REAL,
    acoustic REAL, current REAL, PRIMARY KEY(device_id, ts));
CREATE TABLE IF NOT EXISTS models(model_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, version TEXT NOT NULL,
    artifact_uri TEXT NOT NULL, threshold REAL NOT NULL, status TEXT NOT NULL DEFAULT 'active', trained_at TEXT, UNIQUE(name, version));
CREATE TABLE IF NOT EXISTS predictions(prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT NOT NULL, ts TEXT NOT NULL,
    model_id INTEGER NOT NULL REFERENCES models(model_id), score REAL NOT NULL, threshold REAL NOT NULL, is_anomaly INTEGER NOT NULL,
    latency_ms REAL, FOREIGN KEY(device_id, ts) REFERENCES readings(device_id, ts));
CREATE INDEX IF NOT EXISTS ix_pred_dev_ts ON predictions(device_id, ts);
CREATE TABLE IF NOT EXISTS alerts(alert_id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER REFERENCES predictions(prediction_id),
    device_id TEXT NOT NULL, severity TEXT NOT NULL CHECK(severity IN ('warning','critical')),
    status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','acknowledged','resolved','false_alarm')),
    summary TEXT NOT NULL, main_sensor TEXT, kind TEXT, notified INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, resolved_at TEXT);
CREATE TABLE IF NOT EXISTS alert_actions(action_id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id INTEGER NOT NULL REFERENCES alerts(alert_id),
    action TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL);
CREATE VIEW IF NOT EXISTS v_anomaly_rate_hourly AS
  SELECT device_id, substr(ts,1,13) AS hour, count(*) AS predictions, sum(is_anomaly) AS anomalies,
         round(100.0*sum(is_anomaly)/count(*),2) AS anomaly_pct FROM predictions GROUP BY device_id, substr(ts,1,13);
CREATE VIEW IF NOT EXISTS v_open_alerts AS
  SELECT a.alert_id, a.device_id, a.severity, a.summary, a.created_at, p.score, p.threshold
  FROM alerts a JOIN predictions p USING(prediction_id) WHERE a.status IN ('open','acknowledged');
CREATE VIEW IF NOT EXISTS v_false_alarm_rate AS
  SELECT substr(created_at,1,10) AS day,
         1.0*sum(status='false_alarm')/nullif(sum(status IN ('resolved','false_alarm')),0) AS false_alarm_rate FROM alerts GROUP BY 1;
"""


class SQLiteStore:
    def __init__(self, path=":memory:", check_same_thread=True):
        self.db = sqlite3.connect(path, check_same_thread=check_same_thread); self.db.executescript(SCHEMA); self.model_id = None

    def register_model(self, name, version, uri, threshold):
        cur = self.db.execute("INSERT OR IGNORE INTO models(name,version,artifact_uri,threshold,trained_at) VALUES (?,?,?,?,?)",
                              (name, version, uri, threshold, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        self.model_id = self.db.execute("SELECT model_id FROM models WHERE name=? AND version=?", (name, version)).fetchone()[0]

    def insert_prediction(self, pred) -> int:
        ts = pred["ts"].isoformat(sep=" ")
        r = pred["reading"]
        self.db.execute("INSERT OR IGNORE INTO devices(device_id) VALUES (?)", (pred["device_id"],))
        self.db.execute("UPDATE devices SET last_seen_at=? WHERE device_id=?", (ts, pred["device_id"]))
        self.db.execute("INSERT OR REPLACE INTO readings VALUES (?,?,?,?,?,?)",
                        (pred["device_id"], ts, r["temperature"], r["vibration"], r["acoustic"], r["current"]))
        cur = self.db.execute("INSERT INTO predictions(device_id,ts,model_id,score,threshold,is_anomaly,latency_ms) VALUES (?,?,?,?,?,?,?)",
                              (pred["device_id"], ts, self.model_id, pred["score"], pred["threshold"], int(pred["is_anomaly"]), pred["latency_ms"]))
        return cur.lastrowid

    def insert_alert(self, a) -> int:
        cur = self.db.execute("INSERT INTO alerts(prediction_id,device_id,severity,summary,main_sensor,kind,notified,created_at) VALUES (?,?,?,?,?,?,?,?)",
                              (a["prediction_id"], a["device_id"], a["severity"], a["summary"], a["main_sensor"], a["kind"], int(a["notified"]),
                               a["ts"].isoformat(sep=" ")))
        return cur.lastrowid

    def act(self, alert_id, action, note=""):
        status = {"acknowledge": "acknowledged", "resolve": "resolved", "false_alarm": "false_alarm"}.get(action)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.db.execute("INSERT INTO alert_actions(alert_id,action,note,created_at) VALUES (?,?,?,?)", (alert_id, action, note, now))
        if status:
            self.db.execute("UPDATE alerts SET status=?, resolved_at=CASE WHEN ? IN ('resolved','false_alarm') THEN ? ELSE resolved_at END WHERE alert_id=?",
                            (status, status, now, alert_id))

    def q(self, sql, args=()):
        cur = self.db.execute(sql, args); cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
