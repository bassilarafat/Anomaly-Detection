"""Result figures for the report."""
import sys, json, warnings
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from anomaly import data as D, streaming as ST

BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
def title(fig, t): fig.suptitle(t, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)

main = pd.read_csv(f"{OUT}/results_main.csv"); cv = pd.read_csv(f"{OUT}/results_cv.csv")
st = pd.read_csv(f"{OUT}/results_stress.csv"); th = pd.read_csv(f"{OUT}/results_thresholds.csv")
sm = json.load(open(f"{OUT}/stream_summary.json"))

# ---- fig 6: model comparison ----
cvm = cv.groupby("model").ap.agg(["mean", "std"])
m = main.copy(); m["cv_ap"] = m.model.map(cvm["mean"]); m["cv_sd"] = m.model.map(cvm["std"])
m = m.sort_values("p99_f1")
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
cols = [GRAY if s else BLUE for s in m.supervised]
axes[0].barh(m.model, m.p99_f1, color=cols, height=0.6)
for i, v in enumerate(m.p99_f1): axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
axes[0].set_xlim(0, 1.12); axes[0].set_title("F1 on the test split, label-free threshold"); axes[0].set_xlabel("F1 (higher is better)")
mm = m.dropna(subset=["cv_ap"])
idx = [list(m.model).index(x) for x in mm.model]
axes[1].barh(idx, mm.cv_ap, xerr=mm.cv_sd.fillna(0), color=[GRAY if s else BLUE for s in mm.supervised], height=0.6, error_kw=dict(lw=1, ecolor=INK))
for i, v, e in zip(idx, mm.cv_ap, mm.cv_sd.fillna(0)): axes[1].text(v + e + 0.03, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
axes[1].text(0.99, 0.02, "blank = model not part of the CV runs", transform=axes[1].transAxes, ha="right", fontsize=7.5, color=MUTED)
axes[1].set_xlim(0, 1.2); axes[1].set_title("PR-AUC, blocked time CV (mean, SD over 4 folds)"); axes[1].set_xlabel("average precision (higher is better)")
axes[1].tick_params(axis="y", length=0)
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color=BLUE, label="Unsupervised / rule"), Patch(color=GRAY, label="Supervised reference")], loc="lower right", fontsize=8)
title(fig, "Simple detectors reach F1 near 1.0; the whole-window autoencoder is the clear outlier")
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_models.png"); plt.close(fig)

# ---- fig 7: stress-test heatmap ----
order = ["Mahalanobis", "Isolation Forest", "Autoencoder (per sample)", "Window AE, newest-step error (w=10)", "Window AE (w=10, LSTM-AE stand-in)",
         "Isolation Forest temporal", "Slow-change monitor (CUSUM + stuck)", "Hybrid: Isolation Forest + monitor", "Hybrid: Mahalanobis + monitor"]
types = ["Joint spike (as in dataset)", "Single-sensor spike", "Gradual drift", "Level shift", "Stuck sensor"]
pv = st.pivot(index="model", columns="anomaly_type", values="detection_rate").loc[order, types]
dl = st.pivot(index="model", columns="anomaly_type", values="mean_delay_min").loc[order, types]
fa = st.groupby("model").false_alarms_per_machine_hour.first().loc[order]
cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#84b9f3", "#1757ac"])
fig, ax = plt.subplots(figsize=(10.5, 4.8))
ax.imshow(pv.values, cmap=cmap, vmin=0, vmax=1, aspect="auto"); ax.grid(False)
for k in range(len(order) + 1): ax.axhline(k - 0.5, xmin=0, xmax=len(types) / (len(types) + 1.4), color="#d0d0d0", lw=0.8)
for k in range(len(types) + 1): ax.axvline(k - 0.5, ymin=0, ymax=1, color="#d0d0d0", lw=0.8)
ax.set_xticks(range(len(types))); ax.set_xticklabels([t.replace(" (as in dataset)", "\n(as in dataset)").replace("-sensor", "-sensor\n") for t in types], fontsize=8.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8.5)
for i in range(len(order)):
    for j in range(len(types)):
        v = pv.values[i, j]; d = dl.values[i, j]
        txt = f"{v:.0%}" + (f"\n{d:.0f} min" if not np.isnan(d) and j >= 2 else "")
        ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if v > 0.6 else INK)
ax.set_xlim(-0.5, len(types) + 0.9)
ax.text(len(types) - 0.1, -0.75, "false alarms\nper machine-hour", fontsize=8, color=MUTED, ha="left", va="center")
for i, v in enumerate(fa): ax.text(len(types) + 0.05, i, f"{v:.2f}", ha="left", va="center", fontsize=8.5, color=INK)
title(fig, "Injected anomaly types: share of events detected (and mean delay for slow ones)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig7_stress.png"); plt.close(fig)

# ---- fig 8: threshold trade-off ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
x = th.threshold.values
for c, lab, col in [("real_fault_recall", "real faults (6-8 SD)", BLUE), ("single_sensor_6sd_recall", "single sensor +6 SD", ORANGE),
                    ("single_sensor_5sd_recall", "single sensor +5 SD", "#00b894"), ("single_sensor_4sd_recall", "single sensor +4 SD", "#6a4ce2"),
                    ("single_sensor_3sd_recall", "single sensor +3 SD", "#ec4647")]:
    axes[0].plot(x, th[c], marker="o", ms=4, lw=1.6, color=col, label=lab)
axes[0].axvline(4.297, color=INK, lw=1, ls="--"); axes[0].text(4.32, 0.05, "chosen: 4.30", fontsize=8, color=INK)
axes[0].set_xlabel("threshold on Mahalanobis score"); axes[0].set_ylabel("recall"); axes[0].set_title("Detection rate by anomaly size")
axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
axes[1].semilogy(x, th.false_alarms_per_10h_shift, marker="o", ms=4, lw=1.6, color=BLUE)
axes[1].axvline(4.297, color=INK, lw=1, ls="--")
for xi, yi in zip(x, th.false_alarms_per_10h_shift): axes[1].text(xi, yi * 1.5, f"{yi:g}", fontsize=8, ha="center", color=INK)
axes[1].set_ylim(0.003, 40)
axes[1].set_xlabel("threshold on Mahalanobis score"); axes[1].set_ylabel("false alarms per machine per 10 h"); axes[1].set_title("Expected false-alarm load")
title(fig, "Any threshold between 3.8 and 10.5 gives perfect F1 here, so pick the lowest one the false-alarm budget allows")
fig.tight_layout(); fig.savefig(f"{FIG}/fig8_threshold.png"); plt.close(fig)

# ---- fig 9: latency ----
lat = pd.DataFrame(sm["model_latency"]).sort_values("mean_ms")
fig, ax = plt.subplots(figsize=(8, 2.9))
ax.barh(lat.model, lat.mean_ms, color=[BLUE if "Isolation" not in n else ORANGE for n in lat.model], height=0.55); ax.set_xscale("log")
for i, v in enumerate(lat.mean_ms): ax.text(v * 1.15, i, f"{v:.3f} ms", va="center", fontsize=8.5, color=INK)
ax.set_xlim(1e-3, 1e2); ax.set_xlabel("mean time to score one reading (ms, log scale)"); ax.invert_yaxis()
title(fig, "Single-reading scoring cost (scikit-learn, one CPU core)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig9_latency.png"); plt.close(fig)

# ---- fig 10: score vs threshold for one machine (what the dashboard would show) ----
df = D.time_split(D.load(P)); b = ST.load_bundle(f"{OUT}/models/anomaly_bundle_v1.joblib")
s = b["model"].score(b["scaler"].transform(df)); df["score"] = s
g = df[df.machine_id == "M01"]
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.semilogy(g.timestamp, g.score, color=BLUE, lw=0.8, label="Anomaly score")
f_ = g[g.label == 1]; ax.scatter(f_.timestamp, f_.score, s=12, color=ORANGE, zorder=3, label="Labelled fault")
ax.axhline(b["threshold"], color=INK, lw=1.2, ls="--", label=f"Threshold {b['threshold']:.2f}")
ax.set_ylim(0.3, 60)
ax.axvspan(g[g.split == "test"].timestamp.iloc[0], g.timestamp.iloc[-1], color="#f2f2f2", zorder=0); ax.text(g[g.split == "test"].timestamp.iloc[2], 0.36, "test period", fontsize=8.5, color=MUTED)
ax.set_ylabel("score (log scale)"); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M")); ax.legend(loc="upper left", ncol=3, fontsize=8.5, bbox_to_anchor=(0.0, 1.02))
title(fig, "Machine M01: normal readings stay below the threshold, every labelled fault is far above it")
fig.tight_layout(); fig.savefig(f"{FIG}/fig10_score_vs_threshold.png"); plt.close(fig)
print("figures done")
