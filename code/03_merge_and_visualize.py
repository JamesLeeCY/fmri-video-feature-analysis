"""
Step 3: Merge all metrics & generate visualizations
-----------------------------------------------------
Reads the .tsv files from Step 1 & 2, merges them,
outputs a combined BIDS-compatible .tsv and 4 figure panels.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

DATA_DIR    = "../data"
FIG_DIR     = "../results/figures"
RESULTS_DIR = "../results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
VIDEOS   = ["nature", "urban"]
TR       = 0.752
N_TR     = 900
time_axis = np.arange(N_TR) * TR          # seconds

COLORS = {"nature": "#2ca25f", "urban": "#e34a33"}

# ── Load & merge ──────────────────────────────────────────────────────────
dfs = {}
for v in VIDEOS:
    vt = pd.read_csv(os.path.join(DATA_DIR, f"{v}_visual_temporal.tsv"), sep="\t")
    sem_path = os.path.join(DATA_DIR, f"{v}_semantic.tsv")
    if os.path.exists(sem_path):
        sem = pd.read_csv(sem_path, sep="\t")
        merged = vt.merge(sem, on="tr")
    else:
        merged = vt
        merged["semantic_change"]    = np.nan
        merged["semantic_entropy_w"] = np.nan
    dfs[v] = merged
    out = os.path.join(DATA_DIR, f"{v}_all_metrics.tsv")
    merged.to_csv(out, sep="\t", index=False)
    print(f"Combined TSV saved → {out}")

# ── Figure 1: Time-series overview (3 rows × 1 col per video side by side) ─
metrics_ts = [
    ("spatial_entropy",    "Spatial Entropy (bits)"),
    ("motion_energy",      "Motion Energy (pixel diff)"),
    ("temporal_entropy",   "Temporal Entropy (bits)"),
    ("semantic_change",    "Semantic Change (1−cos)"),
    ("semantic_entropy_w", "Semantic Entropy·W (bits)"),
]

fig, axes = plt.subplots(len(metrics_ts), 1, figsize=(16, 3 * len(metrics_ts)),
                          sharex=True)
fig.suptitle("Video Feature Time Series (TR resolution, 0.752 s/TR)", fontsize=14, y=1.01)

for ax, (col, label) in zip(axes, metrics_ts):
    for v in VIDEOS:
        vals = dfs[v][col].values
        ax.plot(time_axis, vals, color=COLORS[v], lw=0.8, alpha=0.85, label=v)
        # smoothed overlay
        kernel = np.ones(15) / 15
        smoothed = np.convolve(vals, kernel, mode="same")
        ax.plot(time_axis, smoothed, color=COLORS[v], lw=2.0, alpha=0.6)
    ax.set_ylabel(label, fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)

axes[-1].set_xlabel("Time (s)", fontsize=10)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_timeseries.png"), dpi=150, bbox_inches="tight")
plt.close()
print("fig1_timeseries.png saved")

# ── Figure 2: Violin plot comparison ──────────────────────────────────────
fig, axes = plt.subplots(1, len(metrics_ts), figsize=(4 * len(metrics_ts), 5))
fig.suptitle("Distribution Comparison: nature vs. urban", fontsize=13)

for ax, (col, label) in zip(axes, metrics_ts):
    data = [dfs[v][col].dropna().values for v in VIDEOS]
    parts = ax.violinplot(data, positions=[1, 2], showmedians=True,
                          showextrema=True)
    for pc, v in zip(parts["bodies"], VIDEOS):
        pc.set_facecolor(COLORS[v])
        pc.set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(VIDEOS, fontsize=10)
    ax.set_title(label, fontsize=9)
    ax.grid(True, alpha=0.25, axis="y")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_violin.png"), dpi=150, bbox_inches="tight")
plt.close()
print("fig2_violin.png saved")

# ── Figure 3: Power spectrum (FFT) ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Power Spectrum of Entropy Time Series (TR domain)", fontsize=13)

spec_cols = ["spatial_entropy", "motion_energy", "temporal_entropy"]
freqs = np.fft.rfftfreq(N_TR, d=TR)   # Hz

for ax, col in zip(axes, spec_cols):
    for v in VIDEOS:
        vals = dfs[v][col].fillna(dfs[v][col].mean()).values
        vals_z = (vals - vals.mean()) / (vals.std() + 1e-8)
        power = np.abs(np.fft.rfft(vals_z)) ** 2
        ax.semilogy(freqs[1:], power[1:], color=COLORS[v], lw=1.2,
                    alpha=0.85, label=v)
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("Power", fontsize=9)
    ax.set_title(col, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.grid(True, alpha=0.25, which="both")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_spectrum.png"), dpi=150, bbox_inches="tight")
plt.close()
print("fig3_spectrum.png saved")

# ── Figure 4: Correlation matrix between metrics (per video) ──────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Inter-metric Correlation Matrix", fontsize=13)

all_cols = [c for c, _ in metrics_ts]
for ax, v in zip(axes, VIDEOS):
    sub = dfs[v][all_cols].dropna()
    corr = sub.corr()
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(all_cols)))
    ax.set_yticks(range(len(all_cols)))
    short_labels = [c.replace("_entropy", "_ent").replace("semantic_", "sem_")
                    .replace("motion_", "mot_") for c in all_cols]
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_title(v, fontsize=11)
    for i in range(len(all_cols)):
        for j in range(len(all_cols)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_correlation.png"), dpi=150, bbox_inches="tight")
plt.close()
print("fig4_correlation.png saved")

# ── Descriptive statistics summary ────────────────────────────────────────
rows = []
for v in VIDEOS:
    for col, label in metrics_ts:
        s = dfs[v][col].dropna()
        rows.append({
            "video": v, "metric": col,
            "mean": s.mean(), "std": s.std(),
            "min": s.min(), "max": s.max(), "median": s.median()
        })
stats_df = pd.DataFrame(rows)
stats_path = os.path.join(RESULTS_DIR, "summary_statistics.tsv")
stats_df.to_csv(stats_path, sep="\t", index=False, float_format="%.4f")
print(f"summary_statistics.tsv saved → {stats_path}")

print("\n=== All outputs complete ===")
