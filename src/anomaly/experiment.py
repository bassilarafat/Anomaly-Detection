"""Experiment helpers shared by the scripts: feature specs, model zoo, fit/score/evaluate."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import data as D, features as F, models as M, metrics as K

SENS, IMF = D.SENSORS, D.IMFS
# feature spec: name -> (columns, mode, window)
SPECS = {
    "vib": (["vibration"], "point", 1),
    "raw4": (SENS, "point", 1),
    "raw4+IMF1": (SENS + ["IMF_1"], "point", 1),
    "all7": (SENS + IMF, "point", 1),
    "temporal5": (SENS, "temporal", F.TEMPORAL_W),
    "window10": (SENS, "window", 10),
}
# model zoo: display name -> (feature spec, factory, supervised?)
ZOO = {
    "Rule: |z| vibration":            ("vib",       lambda s: M.MaxZ(), False),
    "Rule: max |z| 4 sensors":        ("raw4",      lambda s: M.MaxZ(), False),
    "Mahalanobis":                    ("raw4",      lambda s: M.Mahalanobis(), False),
    "Mahalanobis + IMF_1":            ("raw4+IMF1", lambda s: M.Mahalanobis(), False),
    "Mahalanobis temporal":           ("temporal5", lambda s: M.Mahalanobis(), False),
    "Isolation Forest":               ("raw4",      lambda s: M.IForest(seed=s), False),
    "Isolation Forest + IMF_1":       ("raw4+IMF1", lambda s: M.IForest(seed=s), False),
    "Isolation Forest + all IMFs":    ("all7",      lambda s: M.IForest(seed=s), False),
    "Isolation Forest temporal":      ("temporal5", lambda s: M.IForest(seed=s), False),
    "One-Class SVM":                  ("raw4",      lambda s: M.OCSVM(), False),
    "Autoencoder (per sample)":       ("raw4",      lambda s: M.DenseAE((8, 2, 8), s), False),
    "Window AE (w=10, LSTM-AE stand-in)": ("window10", lambda s: M.DenseAE((32, 8, 32), s), False),
    "Window AE, newest-step error (w=10)": ("window10", lambda s: M.DenseAE((32, 8, 32), s, last_cols=4), False),
    "Logistic Regression (supervised)": ("raw4",    lambda s: M.LogReg(), True),
    "Random Forest (supervised)":     ("raw4",      lambda s: M.RF(s), True),
    "Random Forest + all IMFs (supervised)": ("all7", lambda s: M.RF(s), True),
}


def fit_score(df: pd.DataFrame, name: str, train_mask, seed: int = 42):
    """Fit scaler + model on the training rows only and score every row of df.
    Unsupervised models see only normal rows (clean stretches for windowed/temporal features)."""
    spec_name, factory, supervised = ZOO[name]
    cols, mode, w = SPECS[spec_name]
    y = df["label"].values
    machines = df["machine_id"].values
    train_mask = np.asarray(train_mask)
    scaler = D.MachineScaler(cols).fit(df[train_mask & (y == 0)])
    Z = scaler.transform(df)
    X = F.build(Z, machines, mode, w)
    if supervised:
        fit_rows = train_mask
    else:
        fit_rows = train_mask & (y == 0)
        if mode != "point":
            fit_rows &= F.clean_history(y, machines, F.history_len(mode, w))
    model = factory(seed).fit(X[fit_rows], y[fit_rows])
    scores = model.score(X)
    return dict(name=name, spec=spec_name, scaler=scaler, model=model, scores=scores,
                fit_rows=fit_rows, n_fit=int(fit_rows.sum()), supervised=supervised)


def calib_rows(res: dict, df: pd.DataFrame, val_mask) -> np.ndarray:
    """Held-out normal rows (clean stretches for windowed/temporal features) used to calibrate a label-free threshold."""
    cols, mode, w = SPECS[res["spec"]]
    y = df["label"].values
    rows = np.asarray(val_mask) & (y == 0)
    if mode != "point":
        rows &= F.clean_history(y, df["machine_id"].values, F.history_len(mode, w))
    return rows


def evaluate(res: dict, df: pd.DataFrame, val_mask, test_mask, policy: str = "f1", boot: bool = False, q: float = 99.0):
    """policy 'f1': threshold maximising F1 on validation labels.
    policy 'p99': label-free, the q-th percentile of scores on held-out *normal* validation rows."""
    y = df["label"].values
    s = res["scores"]
    if policy == "f1":
        thr = K.best_f1_threshold(s[val_mask], y[val_mask])
    else:
        thr = K.percentile_threshold(s[calib_rows(res, df, val_mask)], q)
    t = np.asarray(test_mask)
    flag = s[t] >= thr
    out = dict(model=res["name"], threshold=thr, n_test=int(t.sum()), n_test_faults=int(y[t].sum()))
    out.update(K.point_metrics(y[t], flag))
    out.update(K.ranking_metrics(y[t], s[t]))
    out.update(K.event_metrics(y[t], flag, df["machine_id"].values[t]))
    hours = t.sum() / 60.0
    out["false_alarms_per_hour"] = out["fp"] / hours  # all machines pooled
    out["false_alarms_per_machine_hour"] = out["fp"] / (hours)  # rows are minutes of all machines
    if boot:
        out["ci"] = K.bootstrap_ci(y[t], flag)
    return out


def score_new(res: dict, new_df: pd.DataFrame) -> np.ndarray:
    """Score a new stream (sorted by machine_id, then time) with an already fitted result."""
    cols, mode, w = SPECS[res["spec"]]
    Z = res["scaler"].transform(new_df)
    X = F.build(Z, new_df["machine_id"].values, mode, w)
    return res["model"].score(X)
