"""Stress tests with injected anomaly types (the project plan's mitigation for 'no labelled anomalies').
The real data only contains one anomaly type (joint spike). Here we test what else the models can catch."""
import sys, json, warnings
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from anomaly import data as D, experiment as E, metrics as K, monitors as MON

df = D.time_split(D.load(P)); tr = (df.split == "train").values
S = D.SENSORS
facts = json.load(open(f"{OUT}/eda_facts.json"))
shift = np.array([facts["effect"][c]["shift_in_sd"] for c in S])
noise_ratio = np.array([facts["effect"][c]["fault_sd_ratio"] for c in S])

MODELS = ["Isolation Forest", "Mahalanobis", "Autoencoder (per sample)", "Isolation Forest temporal",
          "Mahalanobis temporal", "Window AE (w=10, LSTM-AE stand-in)", "Window AE, newest-step error (w=10)"]
va = (df.split == "val").values
fits = {m: E.fit_score(df, m, tr) for m in MODELS}
base = fits["Isolation Forest"]["scaler"]          # raw-4 per-machine statistics

TYPES = ["Joint spike (as in dataset)", "Single-sensor spike", "Gradual drift", "Stuck sensor", "Level shift"]
LEN = {TYPES[0]: 2, TYPES[1]: 2, TYPES[2]: 40, TYPES[3]: 20, TYPES[4]: 30}

def make_stream(seed=7, minutes=2400):
    rng = np.random.default_rng(seed); rows = []
    for m in ["M01", "M02", "M03"]:
        mu, sd = base.stats[m]
        z = rng.standard_normal((minutes, 4)); y = np.zeros(minutes, int); ev = np.full(minutes, -1); typ = [""] * minutes
        e = 0
        for k, start in enumerate(range(100, minutes - 100, 100)):
            t = TYPES[(k + (0 if m == "M01" else 1 if m == "M02" else 2)) % 5]; n = LEN[t]; sl = slice(start, start + n)
            if t == TYPES[0]:   z[sl] = shift * 1.0 + rng.standard_normal((n, 4)) * noise_ratio
            elif t == TYPES[1]: z[sl, 0] += 4.0
            elif t == TYPES[2]: z[sl, 2] += np.linspace(0, 3.0, n)
            elif t == TYPES[3]: z[sl, 0] = 0.0
            else:               z[sl, 3] += 1.5
            y[sl] = 1; ev[sl] = e; e += 1
            for i in range(start, start + n): typ[i] = t
        d = pd.DataFrame(mu + z * sd, columns=S); d["machine_id"] = m; d["t"] = np.arange(minutes); d["label"] = y; d["event"] = ev; d["type"] = typ
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

sim = make_stream()
mach = sim.machine_id.values; yy = sim.label.values
flags = {}
for name, r in fits.items():
    s = E.score_new(r, sim)
    thr = K.percentile_threshold(r["scores"][E.calib_rows(r, df, va)], 99.0)
    flags[name] = s >= thr
# monitor on standardised raw-4 z
Z = base.transform(sim)
# calibrate the monitor on anomaly-free noise: false alarms per machine-hour
rng = np.random.default_rng(1)
cal = {}
for h in [5, 6, 8, 10]:
    zz = rng.standard_normal((60000, 4)); a = MON.run_monitor(zz, np.zeros(len(zz)), h=h)
    cal[h] = float(a.sum() / (len(zz) / 60))
print("monitor false alarms per machine-hour on pure noise, by CUSUM h:", {k: round(v, 3) for k, v in cal.items()})
H = 8.0
mon_alarm = MON.run_monitor(Z, mach, h=H)
flags["Slow-change monitor (CUSUM + stuck)"] = mon_alarm
for nm in ["Isolation Forest", "Mahalanobis"]:   # hybrids as deployed: the point model's flags are kept out of the CUSUM
    flags[f"Hybrid: {nm} + monitor"] = flags[nm] | MON.run_monitor(Z, mach, skip=flags[nm], h=H)

rows = []
hours_total = len(sim) / 60.0
for name, f in flags.items():
    neg = yy == 0
    fa_hr = float((f & neg).sum() / hours_total * 3 / 3)  # all machines pooled / machine-hours
    for t in TYPES:
        sub = sim[sim.type == t]; n_ev = n_det = 0; delays = []
        for (m, e), g in sub.groupby(["machine_id", "event"]):
            idx = g.index.values; n_ev += 1
            hit = np.where(f[idx])[0]
            if len(hit): n_det += 1; delays.append(int(hit[0]))
        rows.append(dict(model=name, anomaly_type=t, events=n_ev, detected=n_det, detection_rate=n_det / n_ev,
                         mean_delay_min=float(np.mean(delays)) if delays else np.nan, false_alarms_per_machine_hour=fa_hr))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/results_stress.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.pivot(index="model", columns="anomaly_type", values="detection_rate").round(2).to_string())
print(res.pivot(index="model", columns="anomaly_type", values="mean_delay_min").round(1).to_string())
print(res.groupby("model").false_alarms_per_machine_hour.first().round(3).to_string())
print(res[res.model == "Isolation Forest"][["anomaly_type", "events"]].to_string())
