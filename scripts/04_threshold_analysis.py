"""Threshold / operating-point analysis for the selected detector (Mahalanobis distance on 4 sensors)."""
import sys, json, warnings
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import chi2
from anomaly import data as D, experiment as E, metrics as K

df = D.time_split(D.load(P)); y = df.label.values
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]
r = E.fit_score(df, "Mahalanobis", tr); s = r["scores"]
vt = va | te
print("Mahalanobis score ranges on val+test: normal max %.2f | 99.9pct %.2f | fault min %.2f | fault 5pct %.2f | fault median %.2f" % (
    s[vt & (y == 0)].max(), np.percentile(s[vt & (y == 0)], 99.9), s[vt & (y == 1)].min(), np.percentile(s[vt & (y == 1)], 5), np.median(s[vt & (y == 1)])))
print("Normal-score check vs chi distribution (4 dof): empirical 99pct %.2f vs theory %.2f ; 95pct %.2f vs %.2f" % (
    np.percentile(s[tr & (y == 0)], 99), np.sqrt(chi2.ppf(.99, 4)), np.percentile(s[tr & (y == 0)], 95), np.sqrt(chi2.ppf(.95, 4))))
f1thr = K.best_f1_threshold(s[va], y[va]); print("val-tuned F1 threshold:", round(f1thr, 3))
rng = np.random.default_rng(3)
rows = []
for q in [0.99, 0.995, 0.999, 0.9999, 0.99999]:
    thr = float(np.sqrt(chi2.ppf(q, 4)))
    fa_hr = (1 - q) * 60
    rec_real = float((s[vt & (y == 1)] >= thr).mean())
    # simulated recall for a single-sensor spike of k sigma on a standardised normal background
    sims = {}
    for k in [3, 4, 5, 6]:
        z = rng.standard_normal((200000, 4)); z[:, 0] += k
        sims[f"single_sensor_{k}sd_recall"] = float((np.sqrt((z ** 2).sum(1)) >= thr).mean())
    rows.append(dict(quantile=q, threshold=thr, expected_false_alarms_per_machine_hour=fa_hr,
                     false_alarms_per_10h_shift=fa_hr * 10, real_fault_recall=rec_real, **sims))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/results_thresholds.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string())
# empirical false alarms at those thresholds on held-out normals (val+test)
for q in [0.99, 0.999, 0.9999]:
    thr = np.sqrt(chi2.ppf(q, 4)); n = (s[vt & (y == 0)] >= thr).sum(); print("q", q, "thr", round(thr, 2), "held-out normal false alarms:", int(n), "of", int((vt & (y == 0)).sum()))
