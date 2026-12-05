"""Main experiments: model comparison, blocked time CV, leave-one-machine-out, feature importance."""
import sys, json, time, warnings
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from anomaly import data as D, experiment as E, features as F

df = D.time_split(D.load(P))
y = df.label.values
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

# ---------- A. main comparison on the time-ordered split ----------
rows, fits = [], {}
for name in E.ZOO:
    r = E.fit_score(df, name, tr)
    fits[name] = r
    a = E.evaluate(r, df, va, te, "f1", boot=True)
    b = E.evaluate(r, df, va, te, "p99")
    ci = a.pop("ci")
    rows.append(dict(model=name, features=r["spec"], n_fit=r["n_fit"], supervised=r["supervised"],
                     thr_f1=a["threshold"], precision=a["precision"], recall=a["recall"], f1=a["f1"],
                     f1_ci_lo=ci["f1"][0], f1_ci_hi=ci["f1"][1], recall_ci_lo=ci["recall"][0],
                     fpr=a["fpr"], fp=a["fp"], fn=a["fn"], ap=a["ap"], roc_auc=a["roc_auc"],
                     event_recall=a["event_recall"], mean_delay_min=a["mean_delay"],
                     thr_p99=b["threshold"], p99_precision=b["precision"], p99_recall=b["recall"],
                     p99_f1=b["f1"], p99_fpr=b["fpr"], p99_fp=b["fp"], p99_fn=b["fn"]))
main = pd.DataFrame(rows)
main.to_csv(f"{OUT}/results_main.csv", index=False)
joblib.dump(fits, f"{OUT}/fits.joblib")
print("n test rows/faults:", te.sum(), y[te].sum(), "| val:", va.sum(), y[va].sum(), "| train:", tr.sum(), y[tr].sum())

# ---------- B. blocked, expanding-window time CV (threshold-free + val-tuned F1) ----------
cv_models = ["Rule: |z| vibration", "Mahalanobis", "Isolation Forest", "Autoencoder (per sample)",
             "Isolation Forest temporal", "Window AE (w=10, LSTM-AE stand-in)", "Window AE, newest-step error (w=10)", "Random Forest (supervised)"]
cv_rows = []
t_idx = df.t.values
for k in [2, 3, 4, 5]:
    trn = t_idx < 75 * k
    val = (t_idx >= 75 * k) & (t_idx < 100 * k)
    tst = (t_idx >= 100 * k) & (t_idx < 100 * (k + 1))
    for name in cv_models:
        r = E.fit_score(df, name, trn)
        a = E.evaluate(r, df, val, tst, "f1")
        cv_rows.append(dict(fold=k, model=name, faults=a["n_test_faults"], ap=a["ap"], roc_auc=a["roc_auc"],
                            f1=a["f1"], recall=a["recall"], fpr=a["fpr"], precision=a["precision"]))
cv = pd.DataFrame(cv_rows)
cv.to_csv(f"{OUT}/results_cv.csv", index=False)

# ---------- C. leave-one-machine-out (unseen machine) ----------
lo_rows = []
for m in sorted(df.machine_id.unique()):
    other = (df.machine_id != m).values
    trn = other & (t_idx < 420)
    val = other & (t_idx >= 420) & (t_idx < 510)
    tst = (df.machine_id == m).values
    for name in cv_models:
        r = E.fit_score(df, name, trn)
        a = E.evaluate(r, df, val, tst, "f1")
        lo_rows.append(dict(held_out=m, model=name, faults=a["n_test_faults"], ap=a["ap"], roc_auc=a["roc_auc"],
                            f1=a["f1"], recall=a["recall"], fpr=a["fpr"], precision=a["precision"]))
lo = pd.DataFrame(lo_rows)
lo.to_csv(f"{OUT}/results_lomo.csv", index=False)

# ---------- D. which columns carry the signal? ----------
feat_rows = []
for c in D.SENSORS + D.IMFS:
    z = (df[c] - df.groupby("machine_id")[c].transform("mean")) / df.groupby("machine_id")[c].transform("std")
    feat_rows.append(dict(feature=c, ap_abs_z=average_precision_score(y, z.abs()),
                          auc_abs_z=roc_auc_score(y, z.abs()), auc_signed=roc_auc_score(y, z)))
feat = pd.DataFrame(feat_rows)
rf = fits["Random Forest + all IMFs (supervised)"]
cols, mode, w = E.SPECS["all7"]
Zall = rf["scaler"].transform(df)
vt = va | te
pi = permutation_importance(rf["model"].m, Zall[vt], y[vt], n_repeats=30, random_state=42, scoring="average_precision")
feat["rf_perm_importance_ap"] = pi.importances_mean
feat.to_csv(f"{OUT}/results_features.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n=== A. main comparison (test, val-tuned F1 threshold) ===")
print(main[["model", "n_fit", "precision", "recall", "f1", "f1_ci_lo", "f1_ci_hi", "fpr", "fp", "fn", "ap", "roc_auc", "event_recall", "mean_delay_min"]].round(3).to_string())
print("\n=== A2. label-free threshold (p99 of training-normal scores) ===")
print(main[["model", "p99_precision", "p99_recall", "p99_f1", "p99_fpr", "p99_fp", "p99_fn"]].round(3).to_string())
print("\n=== B. blocked CV (mean +- sd over 4 folds) ===")
print(cv.groupby("model")[["ap", "roc_auc", "f1", "recall", "fpr"]].agg(["mean", "std"]).round(3).to_string())
print(cv.pivot(index="model", columns="fold", values="faults").iloc[0].to_dict())
print("\n=== C. leave-one-machine-out (mean over 3 held-out machines) ===")
print(lo.groupby("model")[["ap", "roc_auc", "f1", "recall", "fpr"]].agg(["mean", "std"]).round(3).to_string())
print("\n=== D. feature signal ===")
print(feat.round(3).to_string())
