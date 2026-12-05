"""EDA: figures + a JSON of the facts quoted in the report."""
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
from scipy import stats
from anomaly import data as D

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
df = D.load(P)
S, I = D.SENSORS, D.IMFS
y = df.label.values
facts = {}

# ---------- facts ----------
facts["shape"] = list(df.shape)
facts["fault_rate"] = float(y.mean()); facts["faults"] = int(y.sum())
facts["per_machine_fault_rate"] = df.groupby("machine_id").label.mean().round(4).to_dict()
norm, flt = df[df.label == 0], df[df.label == 1]
d = {}
for c in S + I:
    sd = norm[c].std(ddof=1)
    d[c] = dict(normal_mean=float(norm[c].mean()), normal_sd=float(sd), fault_mean=float(flt[c].mean()),
                shift_in_sd=float((flt[c].mean() - norm[c].mean()) / sd),
                fault_sd_ratio=float(flt[c].std(ddof=1) / sd),
                abs_ratio=float(flt[c].abs().mean() / norm[c].abs().mean()))
facts["effect"] = d
facts["normality_normal_rows"] = {c: dict(skew=float(stats.skew(norm[c])), excess_kurtosis=float(stats.kurtosis(norm[c]))) for c in S}
cn = norm[S].corr().values; cn_off = cn[~np.eye(4, dtype=bool)]
cp = df[S].corr().values; cp_off = cp[~np.eye(4, dtype=bool)]
facts["sensor_corr_pooled_range"] = [float(cp_off.min()), float(cp_off.max())]
facts["sensor_corr_normal_only_range"] = [float(cn_off.min()), float(cn_off.max())]
# runs
runs = []
for m, g in df.groupby("machine_id"):
    yy = g.label.values; i = 0
    while i < len(yy):
        if yy[i]:
            j = i
            while j + 1 < len(yy) and yy[j + 1]: j += 1
            runs.append(j - i + 1); i = j + 1
        else: i += 1
facts["fault_runs"] = {int(k): int(v) for k, v in pd.Series(runs).value_counts().sort_index().items()}
ac = {}
for c in S + ["IMF_1"]:
    ac[c] = float(np.mean([g[c].autocorr(1) for _, g in df.groupby("machine_id")]))
facts["lag1_autocorr"] = ac
facts["lag1_autocorr_label"] = float(np.mean([g.label.autocorr(1) for _, g in df.groupby("machine_id")]))
facts["fault_rate_by_hour"] = df.assign(h=df.timestamp.dt.hour).groupby("h").label.mean().round(3).to_dict()
piv = df.pivot(index="t", columns="machine_id", values="IMF_3")
facts["IMF3_identical_across_machines"] = bool((piv.nunique(axis=1) == 1).all())
piv2 = df.pivot(index="t", columns="machine_id", values="IMF_2")
facts["IMF2_identical_across_machines"] = bool((piv2.nunique(axis=1) == 1).all())
facts["IMF3_range"] = [float(df.IMF_3.min()), float(df.IMF_3.max())]
facts["IMF3_period_guess"] = None
x = df[df.machine_id == "M01"].IMF_3.values
f = np.abs(np.fft.rfft(x - x.mean())); k = int(np.argmax(f[1:]) + 1); facts["IMF3_dominant_cycles_per_600"] = k
facts["labels_independent_of_IMF3"] = float(abs(np.corrcoef(df.IMF_3, y)[0, 1]))
# IQR outliers vs faults
o = {}
for c in S:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    mask = (df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)
    o[c] = dict(outliers=int(mask.sum()), outliers_that_are_faults=int((mask & (df.label == 1)).sum()))
facts["iqr_outliers"] = o
facts["class_overlap"] = {c: dict(normal_above_fault_min=int((norm[c] >= flt[c].min()).sum()),
                                  fault_below_normal_max=int((flt[c] <= norm[c].max()).sum())) for c in S}
nsig = ((flt[S] - norm[S].mean()) / norm[S].std(ddof=1) > 2).sum(axis=1)
facts["faults_by_n_sensors_above_2sd"] = {int(k): int(v) for k, v in nsig.value_counts().sort_index().items()}
json.dump(facts, open(f"{OUT}/eda_facts.json", "w"), indent=1)

# ---------- fig 1: overview ----------
fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
for ax, (m, g) in zip(axes, df.groupby("machine_id")):
    ax.plot(g.timestamp, g.vibration, color=BLUE, lw=0.8, label="Vibration")
    f_ = g[g.label == 1]
    ax.scatter(f_.timestamp, f_.vibration, s=14, color=ORANGE, zorder=3, label="Labelled fault")
    ax.set_title(f"{m}: {int(g.label.sum())} faults in {len(g)} minutes", fontsize=10)
    ax.set_ylabel("vibration")
for a in axes: a.set_ylim(0.55, 1.6)
axes[0].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.32))
axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
fig.suptitle("Faults are short isolated spikes, spread evenly over the day", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_timeseries.png"); plt.close(fig)

# ---------- fig 2: distributions ----------
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, c in zip(axes, S):
    lo, hi = df[c].min(), df[c].max(); bins = np.linspace(lo, hi, 40)
    ax.hist(norm[c], bins=bins, color=BLUE, alpha=0.85, label="Normal", density=True)
    ax.hist(flt[c], bins=bins, color=ORANGE, alpha=0.85, label="Fault", density=True)
    ax.set_title(c, fontsize=10); ax.set_yticks([])
    ax.text(0.97, 0.93, f"shift = +{d[c]['shift_in_sd']:.1f} SD", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
axes[0].legend(loc="center right", fontsize=8)
fig.suptitle("Every sensor jumps by roughly 6 to 8 normal standard deviations during a fault", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_distributions.png"); plt.close(fig)

# ---------- fig 3: correlation, pooled vs normal-only ----------
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
cols = S + I
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, sub, cl) in zip(axes, [("All rows (what the first heatmap showed)", df, cols + ["label"]),
                                        ("Normal rows only", norm, cols)]):
    C = sub[cl].corr().values
    im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl, rotation=45, ha="right"); ax.set_yticks(range(len(cl))); ax.set_yticklabels(cl)
    ax.grid(False); ax.set_title(title, fontsize=10)
    for i in range(len(cl)):
        for j in range(len(cl)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(C[i, j]) > 0.6 else INK)
fig.subplots_adjust(wspace=0.55, right=0.88)
fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson r")
fig.suptitle("The 0.8 correlation between sensors comes entirely from the faults: it vanishes in normal data", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.savefig(f"{FIG}/fig3_correlation.png"); plt.close(fig)

# ---------- fig 4: structure of faults ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
rl = pd.Series(runs).value_counts().sort_index()
axes[0].bar(rl.index.astype(str), rl.values, color=BLUE, width=0.55)
for xx, v in zip(range(len(rl)), rl.values): axes[0].text(xx, v + 2, str(v), ha="center", fontsize=9, color=INK)
axes[0].set_title("Fault length (minutes)"); axes[0].set_xlabel("consecutive anomalous minutes"); axes[0].set_ylabel("events")
lags = range(1, 11)
for c, col in [("vibration", BLUE), ("temperature", ORANGE)]:
    vals = [np.mean([g[c].autocorr(l) for _, g in df.groupby("machine_id")]) for l in lags]
    axes[1].plot(list(lags), vals, marker="o", ms=4, color=col, lw=1.5, label=c)
axes[1].axhline(0, color="#999999", lw=0.8); axes[1].set_ylim(-0.3, 0.3)
axes[1].axhspan(-2 / np.sqrt(600), 2 / np.sqrt(600), color="#eeeeee", zorder=0); axes[1].text(10, 0.25, "grey band: what pure noise would produce", ha="right", fontsize=7.5, color=MUTED)
axes[1].set_title("Autocorrelation of raw readings"); axes[1].set_xlabel("lag (minutes)"); axes[1].legend()
vals = [np.mean([g[c].autocorr(l) for _, g in df[df.label == 0].groupby("machine_id")]) for l in lags for c in ["vibration"]]
axes[1].plot(list(lags), vals, marker="s", ms=4, color="#666666", lw=1.2, ls="--", label="vibration, normal rows")
axes[1].legend(fontsize=8)
h = df.assign(h=df.timestamp.dt.hour).groupby(["h", "machine_id"]).label.mean().unstack() * 100
for m, col in zip(h.columns, [BLUE, ORANGE, "#00b894"]): axes[2].plot(h.index, h[m], marker="o", ms=4, lw=1.5, color=col, label=m)
axes[2].set_ylim(0, 25); axes[2].set_title("Fault rate by hour of day"); axes[2].set_xlabel("hour"); axes[2].set_ylabel("% of minutes"); axes[2].legend(ncol=3, fontsize=8)
fig.suptitle("No temporal structure: faults are independent short spikes, not developing trends", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_structure.png"); plt.close(fig)

# ---------- fig 5: IMFs ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].scatter(norm.vibration, norm.IMF_1, s=6, color=BLUE, alpha=0.5, label="Normal")
axes[0].scatter(flt.vibration, flt.IMF_1, s=8, color=ORANGE, alpha=0.7, label="Fault")
axes[0].set_xlabel("vibration"); axes[0].set_ylabel("IMF_1"); axes[0].set_title("IMF_1 tracks vibration"); axes[0].legend(markerscale=2, fontsize=8)
bins = np.linspace(0, df.IMF_2.abs().max(), 30)
axes[1].hist(norm.IMF_2.abs(), bins=bins, color=BLUE, alpha=0.85, density=True, label="Normal")
axes[1].hist(flt.IMF_2.abs(), bins=bins, color=ORANGE, alpha=0.85, density=True, label="Fault")
axes[1].set_title("|IMF_2| is larger in faults"); axes[1].set_xlabel("|IMF_2|"); axes[1].set_yticks([]); axes[1].legend(fontsize=8)
g = df[df.machine_id == "M01"]
axes[2].plot(g.t, g.IMF_3, color=BLUE, lw=1.0); axes[2].set_title("IMF_3: slow cycle, same in all machines"); axes[2].set_xlabel("minute"); axes[2].set_ylabel("IMF_3")
fig.suptitle("The IMF columns: IMF_1 follows vibration, IMF_2 carries a weak amplitude signal, IMF_3 is unrelated to faults", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_imf.png"); plt.close(fig)
print(json.dumps(facts, indent=1)[:6000])
