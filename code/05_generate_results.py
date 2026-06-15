"""
Generate Results: Figures 1-5 + summary statistics
Metrics: Spatial Entropy, Motion Energy, Temporal Entropy, Object Entropy
Output: D:\BXF\docs\video_tasks\Results\
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.fft import rfft, rfftfreq
import os

# ── Paths ─────────────────────────────────────────────────────────────
# NOTE: object_probs.npy is a large intermediate file and is not included
# in this repo; FIG 5's class-distribution panel will be skipped if absent.
BASE    = "../data"
OUT_DIR = "../results"
FIG_DIR = "../results/figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

TR    = 0.752
N_TR  = 900
COLORS = {"nature": "#2ca25f", "urban": "#e34a33"}
METRICS = ["spatial_entropy", "motion_energy", "temporal_entropy", "object_entropy"]
LABELS  = ["Spatial Entropy (bits)", "Motion Energy (px)", "Temporal Entropy (bits)", "Object Entropy (bits)"]
SHORT   = ["H_spatial", "ME", "H_temporal", "H_object"]

# ── Load data ─────────────────────────────────────────────────────────
dfs = {}
for v in ["nature", "urban"]:
    vt = pd.read_csv(f"{BASE}/{v}_visual_temporal.tsv", sep="\t")
    oe = pd.read_csv(f"{BASE}/{v}_object_entropy.tsv",  sep="\t")
    df = vt[["tr","spatial_entropy","motion_energy","temporal_entropy"]].merge(
         oe[["tr","object_entropy","n_detections","dominant_class"]], on="tr")
    dfs[v] = df

# ── Save merged TSV ───────────────────────────────────────────────────
for v, df in dfs.items():
    df.to_csv(f"{OUT_DIR}/{v}_results.tsv", sep="\t", index=False)

# ═══════════════════════════════════════════════════════════════════════
# FIG 1 – Time series (4 metrics × 2 videos)
# ═══════════════════════════════════════════════════════════════════════
time_axis = np.arange(N_TR) * TR
kernel21  = np.ones(21) / 21

fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
fig.suptitle("Low-Level Visual Feature Time Series (TR = 0.752 s,  N = 900)",
             fontsize=14, fontweight="bold", y=1.01)

for row, (metric, ylabel) in enumerate(zip(METRICS, LABELS)):
    ax = axes[row]
    for v in ["nature", "urban"]:
        vals  = dfs[v][metric].values.astype(float)
        valid = np.where(np.isnan(vals), 0, vals)
        sm    = np.convolve(valid, kernel21, mode="same")
        # raw (thin, transparent)
        ax.plot(time_axis, vals, color=COLORS[v], lw=0.5, alpha=0.25)
        # smoothed
        if metric == "object_entropy":
            sm_plot = np.where(np.isnan(vals), np.nan, sm)
            ax.plot(time_axis, sm_plot, color=COLORS[v], lw=2.2, label=v)
        else:
            ax.plot(time_axis, sm, color=COLORS[v], lw=2.2, label=v)
        mean_val = np.nanmean(vals)
        ax.axhline(mean_val, color=COLORS[v], lw=0.9, ls="--", alpha=0.5)
        ax.annotate(f"{v} μ={mean_val:.3f}", xy=(0.02, 0.88 if v == "urban" else 0.72),
                    xycoords="axes fraction", fontsize=8, color=COLORS[v])
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.15)
    if metric == "object_entropy":
        no_det = dfs["nature"]["n_detections"].eq(0).sum()
        ax.annotate(f"nature no-detect: {no_det}/900", xy=(0.55, 0.88),
                    xycoords="axes fraction", fontsize=7.5, color="orange")

axes[-1].set_xlabel("Time (s)", fontsize=9)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig1_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig1_timeseries.png saved")

# ═══════════════════════════════════════════════════════════════════════
# FIG 2 – Violin + statistics
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(16, 6))
fig.suptitle("Nature vs Urban: Distribution Comparison", fontsize=13, fontweight="bold")

for ax, metric, ylabel, short in zip(axes, METRICS, LABELS, SHORT):
    n_vals = dfs["nature"][metric].dropna().values
    u_vals = dfs["urban"][metric].dropna().values

    parts = ax.violinplot([n_vals, u_vals], positions=[1, 2],
                          showmedians=True, showextrema=True)
    for pc, col in zip(parts["bodies"], [COLORS["nature"], COLORS["urban"]]):
        pc.set_facecolor(col); pc.set_alpha(0.65)
    for key in ["cmedians","cmins","cmaxes","cbars"]:
        parts[key].set_color("black"); parts[key].set_linewidth(1.2)

    # Welch t-test + Cohen's d
    t, p = stats.ttest_ind(n_vals, u_vals, equal_var=False)
    pool_std = np.sqrt((n_vals.std()**2 + u_vals.std()**2) / 2)
    d = (u_vals.mean() - n_vals.mean()) / (pool_std + 1e-9)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Nature", "Urban"], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_title(short, fontsize=11, fontweight="bold")
    ax.text(1.5, ax.get_ylim()[1] * 0.95,
            f"{sig}\nd={d:.2f}", ha="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    ax.grid(True, alpha=0.2, axis="y")

plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_violin.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig2_violin.png saved")

# ═══════════════════════════════════════════════════════════════════════
# FIG 3 – Power spectrum (Welch periodogram approximation via FFT)
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle("Power Spectral Density (FFT, TR = 0.752 s)", fontsize=13, fontweight="bold")

for col, (metric, short) in enumerate(zip(METRICS, SHORT)):
    ax = axes[col]
    for v in ["nature", "urban"]:
        vals   = dfs[v][metric].values.astype(float)
        mean_v = np.nanmean(vals)
        vals_f = np.where(np.isnan(vals), mean_v, vals)
        vals_d = vals_f - np.mean(vals_f)
        win    = np.hanning(len(vals_d))
        fft_v  = np.abs(rfft(vals_d * win))**2
        freqs  = rfftfreq(len(vals_d), d=TR)
        ax.semilogy(freqs[1:], fft_v[1:], color=COLORS[v], lw=1.4, alpha=0.85, label=v)
    ax.axvline(1/TR, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax.set_xlabel("Frequency (Hz)", fontsize=8)
    ax.set_ylabel("Power" if col == 0 else "", fontsize=8)
    ax.set_title(short, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2, which="both")

plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig3_spectrum.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig3_spectrum.png saved")

# ═══════════════════════════════════════════════════════════════════════
# FIG 4 – Inter-metric correlation matrix
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Inter-Metric Pearson Correlations", fontsize=13, fontweight="bold")

for ax, v in zip(axes, ["nature", "urban"]):
    df_sub = dfs[v][METRICS].dropna()
    corr   = df_sub.corr()
    im = ax.imshow(corr.values, vmin=-1, vmax=1,
                   cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(SHORT, fontsize=9)
    ax.set_title(v.capitalize(), fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr.values[i,j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if abs(corr.values[i,j]) > 0.5 else "black")

plt.colorbar(im, ax=axes[-1], fraction=0.04)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig4_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig4_correlation.png saved")

# ═══════════════════════════════════════════════════════════════════════
# FIG 5 – Object Entropy deep-dive
#   Left:  Top-15 COCO class mean probabilities (nature vs urban)
#   Right: Object entropy scatter vs Motion Energy
# ═══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 7))
gs  = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[2, 2, 1.5])
fig.suptitle("Object Entropy Deep-Dive", fontsize=13, fontweight="bold")

# ── left: class distribution bars ──────────────────────────────────
ax_bar = fig.add_subplot(gs[0])
for vn in ["nature", "urban"]:
    probs_path = f"{BASE}/{vn}_object_probs.npy"
    if os.path.exists(probs_path):
        probs = np.load(probs_path)
        mean_p = np.nanmean(probs, axis=0)
        top15  = np.argsort(mean_p)[::-1][:15]
        COCO_CLASSES = [
            "person","bicycle","car","motorcycle","airplane","bus","train","truck",
            "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
            "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
            "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
            "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
            "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
            "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
            "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
            "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
            "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
            "hair drier","toothbrush",
        ]
        names  = [COCO_CLASSES[i] for i in top15]
        vals_b = mean_p[top15]
        offset = -0.18 if vn == "nature" else 0.18
        ax_bar.barh([i + offset for i in range(15)], vals_b[::-1],
                    height=0.35, color=COLORS[vn], alpha=0.8, label=vn)
        if vn == "nature":
            ax_bar.set_yticks(range(15))
            ax_bar.set_yticklabels(names[::-1], fontsize=8.5)

ax_bar.set_xlabel("Mean Probability", fontsize=9)
ax_bar.set_title("Top-15 COCO Classes", fontsize=10, fontweight="bold")
ax_bar.legend(fontsize=9); ax_bar.grid(True, alpha=0.2, axis="x")

# ── middle: object entropy scatter vs motion energy ─────────────────
ax_sc = fig.add_subplot(gs[1])
for vn in ["nature", "urban"]:
    df = dfs[vn].dropna(subset=["object_entropy","motion_energy"])
    x  = df["motion_energy"].values
    y  = df["object_entropy"].values
    ax_sc.scatter(x, y, s=6, alpha=0.35, color=COLORS[vn], label=vn)
    if len(x) > 5:
        r, p = stats.pearsonr(x, y)
        sig  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax_sc.annotate(f"{vn}: r={r:.3f}{sig}", xy=(0.05, 0.92 - (0.1 if vn=="urban" else 0)),
                       xycoords="axes fraction", fontsize=9, color=COLORS[vn])
ax_sc.set_xlabel("Motion Energy (px)", fontsize=9)
ax_sc.set_ylabel("Object Entropy (bits)", fontsize=9)
ax_sc.set_title("H_object vs Motion Energy", fontsize=10, fontweight="bold")
ax_sc.legend(fontsize=9); ax_sc.grid(True, alpha=0.2)

# ── right: detection rate bar ────────────────────────────────────────
ax_det = fig.add_subplot(gs[2])
for i, vn in enumerate(["nature", "urban"]):
    total  = len(dfs[vn])
    detect = dfs[vn]["n_detections"].gt(0).sum()
    ax_det.bar(i, detect/total*100, color=COLORS[vn], alpha=0.85, width=0.5)
    ax_det.text(i, detect/total*100 + 1, f"{detect/total*100:.1f}%",
                ha="center", fontsize=10, fontweight="bold")
ax_det.set_xticks([0,1]); ax_det.set_xticklabels(["Nature","Urban"], fontsize=10)
ax_det.set_ylabel("Detection Rate (%)", fontsize=9)
ax_det.set_title("YOLO Detection Rate\n(YOLOv8n, COCO 80)", fontsize=10, fontweight="bold")
ax_det.set_ylim(0, 105); ax_det.grid(True, alpha=0.2, axis="y")

plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig5_object_entropy.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig5_object_entropy.png saved")

# ═══════════════════════════════════════════════════════════════════════
# Summary statistics TSV
# ═══════════════════════════════════════════════════════════════════════
rows = []
for metric, short in zip(METRICS, SHORT):
    n_v = dfs["nature"][metric].dropna().values
    u_v = dfs["urban"][metric].dropna().values
    t, p = stats.ttest_ind(n_v, u_v, equal_var=False)
    pool_std = np.sqrt((n_v.std()**2 + u_v.std()**2) / 2)
    d = (u_v.mean() - n_v.mean()) / (pool_std + 1e-9)
    rows.append({
        "metric":         short,
        "nature_mean":    round(n_v.mean(), 4),
        "nature_std":     round(n_v.std(),  4),
        "urban_mean":     round(u_v.mean(), 4),
        "urban_std":      round(u_v.std(),  4),
        "t_stat":         round(t, 4),
        "p_value":        round(p, 6),
        "cohens_d":       round(d, 4),
    })

stats_df = pd.DataFrame(rows)
stats_df.to_csv(f"{OUT_DIR}/summary_statistics.tsv", sep="\t", index=False)
print("\n=== Summary Statistics ===")
print(stats_df.to_string(index=False))
print(f"\nAll outputs saved to {OUT_DIR}")
