"""Metrics required by the project: precision, recall, F1, false-positive rate, detection latency."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Threshold (flag if score >= thr) maximising F1; returned as a midpoint for stability."""
    order = np.argsort(-scores)
    s, yy = scores[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    P = yy.sum()
    f1 = 2 * tp / (tp + fp + P)  # = 2PR/(P+R) expressed with counts
    last = np.r_[s[1:] != s[:-1], True]  # only cut between distinct scores
    f1 = np.where(last, f1, -1)
    i = int(np.argmax(f1))
    nxt = s[i + 1] if i + 1 < len(s) else s[i] - 1e-9
    return float((s[i] + nxt) / 2)


def percentile_threshold(normal_scores: np.ndarray, q: float = 99.0) -> float:
    return float(np.percentile(normal_scores, q))


def point_metrics(y: np.ndarray, flag: np.ndarray) -> dict:
    y = y.astype(bool); flag = flag.astype(bool)
    tp = int((y & flag).sum()); fp = int((~y & flag).sum())
    fn = int((y & ~flag).sum()); tn = int((~y & ~flag).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, fpr=fpr)


def event_metrics(y: np.ndarray, flag: np.ndarray, machines: np.ndarray) -> dict:
    """An event = consecutive anomalous rows of one machine. Detected if any row of it is flagged.
    Detection delay (samples = minutes) = first flagged row - event start (0 = caught at onset)."""
    n_ev = det = 0
    delays = []
    for m in np.unique(machines):
        idx = np.where(machines == m)[0]
        yy, ff = y[idx].astype(bool), flag[idx].astype(bool)
        i = 0
        while i < len(yy):
            if yy[i]:
                j = i
                while j + 1 < len(yy) and yy[j + 1]:
                    j += 1
                n_ev += 1
                hit = np.where(ff[i:j + 1])[0]
                if len(hit):
                    det += 1
                    delays.append(int(hit[0]))
                i = j + 1
            else:
                i += 1
    return dict(events=n_ev, events_detected=det,
                event_recall=det / n_ev if n_ev else float("nan"),
                mean_delay=float(np.mean(delays)) if delays else float("nan"),
                max_delay=int(max(delays)) if delays else -1)


def ranking_metrics(y, scores) -> dict:
    return dict(ap=float(average_precision_score(y, scores)), roc_auc=float(roc_auc_score(y, scores)))


def bootstrap_ci(y, flag, n=1000, seed=0, keys=("precision", "recall", "f1", "fpr")) -> dict:
    rng = np.random.default_rng(seed)
    res = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = point_metrics(y[i], flag[i])
        for k in keys:
            res[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}
