"""Replay the dataset minute by minute through StreamScorer -> AlertManager -> SQLite (the live-pipeline logic)."""
import sys, json, time, warnings
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from anomaly import data as D, experiment as E, metrics as K, streaming as ST, store as SS

df = D.time_split(D.load(P)); y = df.label.values
tr = (df.split == "train").values

bundle = ST.make_bundle(df, tr, version="v1", quantile=0.999)
ST.save_bundle(bundle, f"{OUT}/models/anomaly_bundle_v1.joblib")
print("threshold:", round(bundle["threshold"], 3), "|", bundle["threshold_rule"])

stream = df.sort_values(["timestamp", "machine_id"]).reset_index(drop=True)
def replay(cooldown_s, store=None):
    scorer = ST.StreamScorer(bundle); notifier = ST.CollectorNotifier()
    am = ST.AlertManager(cooldown_s=cooldown_s, notifiers=[notifier], store=store)
    preds, alerts = [], []
    for row in stream.itertuples(index=False):
        reading = {c: getattr(row, c) for c in D.SENSORS}
        p = scorer.score(row.machine_id, row.timestamp.to_pydatetime(), reading)
        pid = store.insert_prediction(p) if store else None
        a = am.handle(p, pid)
        p["label"] = row.label; p["split"] = row.split; preds.append(p)
        if a: a["label"] = row.label; alerts.append(a)
    return preds, alerts, am, notifier

store = SS.SQLiteStore(":memory:")
store.register_model(bundle["name"], bundle["version"], "outputs/models/anomaly_bundle_v1.joblib", bundle["threshold"])
preds, alerts, am, notifier = replay(300, store)
P_ = pd.DataFrame([{k: v for k, v in p.items() if k not in ("z", "reading")} for p in preds])
res = {}
for part, m in [("whole_day", np.ones(len(P_), bool)), ("test_split", (P_.split == "test").values)]:
    flag = P_.is_anomaly.values[m]; yy = P_.label.values[m]
    mm = K.point_metrics(yy, flag); res[part] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mm.items()}
print("online replay metrics:", json.dumps(res))
print("kinds of anomalies raised:", P_.kind.value_counts().to_dict())
lat = P_.latency_ms.values; ml = P_.model_ms.values
res["latency_ms"] = dict(mean=float(lat.mean()), p95=float(np.percentile(lat, 95)), p99=float(np.percentile(lat, 99)), max=float(lat.max()),
                         model_only_mean=float(ml.mean()))
print("scoring latency per reading (ms):", {k: round(v, 3) for k, v in res["latency_ms"].items()})

# parity: online scores must equal offline scores
Zoff = bundle["scaler"].transform(df); s_off = bundle["model"].score(Zoff)
on = P_.set_index([P_.ts, P_.device_id]).score
chk = np.array([on[(r.timestamp, r.machine_id)] for r in df.head(200).itertuples()])
res["parity_max_abs_diff"] = float(np.abs(chk - s_off[:200]).max()); print("online vs offline score max |diff|:", res["parity_max_abs_diff"])

# cooldown effect on alert volume
cd = []
for c in [0, 60, 300, 900]:
    _, al, am2, nt = replay(c)
    cd.append(dict(cooldown_s=c, alerts_recorded=am2.n_alerts, notifications_sent=am2.n_notified, suppressed=am2.n_suppressed))
res["cooldown"] = cd; print(pd.DataFrame(cd).to_string(index=False))

# severity mix + sample alerts
A = pd.DataFrame(alerts)
res["severity"] = A.severity.value_counts().to_dict()
res["sample_alerts"] = [dict(device=a["device_id"], ts=str(a["ts"]), severity=a["severity"], summary=a["summary"]) for a in alerts[:4]]
print(json.dumps(res["sample_alerts"], indent=1)); print("severity:", res["severity"])

# simulated operator feedback from ground truth, then the dashboard views from the DB design
rows = store.q("SELECT a.alert_id, p.ts, p.device_id FROM alerts a JOIN predictions p USING(prediction_id)")
lab = df.set_index([df.timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"), "machine_id"]).label
for r in rows:
    store.act(r["alert_id"], "resolve" if lab[(r["ts"], r["device_id"])] == 1 else "false_alarm", "simulated feedback from labels")
store.db.commit()
res["db_false_alarm_rate"] = store.q("SELECT * FROM v_false_alarm_rate")
res["db_hourly_top"] = store.q("SELECT * FROM v_anomaly_rate_hourly ORDER BY anomaly_pct DESC LIMIT 3")
res["db_counts"] = {t: store.q(f"SELECT count(*) n FROM {t}")[0]["n"] for t in ["devices", "readings", "predictions", "alerts", "alert_actions"]}
print(json.dumps({k: res[k] for k in ["db_false_alarm_rate", "db_hourly_top", "db_counts"]}, indent=1))

# input validation
sc = ST.StreamScorer(bundle)
for bad in [dict(vibration=float("nan"), acoustic=.6, temperature=65, current=12), dict(vibration=.8, acoustic=.6, temperature=900, current=12), dict(vibration=.8, acoustic=.6, temperature=65)]:
    try: sc.score("M01", pd.Timestamp("2024-07-01").to_pydatetime(), bad); print("ACCEPTED (bug)")
    except ST.InvalidReading as e: print("rejected:", e)

# inference latency of candidate models for a single reading (the service scores one row at a time)
lat_rows = []
for name in ["Mahalanobis", "Isolation Forest", "One-Class SVM", "Autoencoder (per sample)", "Window AE (w=10, LSTM-AE stand-in)"]:
    r = E.fit_score(df, name, tr); cols, mode, w = E.SPECS[r["spec"]]
    from anomaly import features as F
    Z = r["scaler"].transform(df); X = F.build(Z, df.machine_id.values, mode, w)[:300]
    ts_ = []
    for i in range(300):
        t0 = time.perf_counter(); r["model"].score(X[i:i + 1]); ts_.append((time.perf_counter() - t0) * 1000)
    lat_rows.append(dict(model=name, mean_ms=float(np.mean(ts_)), p95_ms=float(np.percentile(ts_, 95))))
res["model_latency"] = lat_rows; print(pd.DataFrame(lat_rows).round(3).to_string(index=False))
json.dump(res, open(f"{OUT}/stream_summary.json", "w"), indent=1, default=str)
