"""
Step 1: Visual (Spatial) Entropy & Temporal Entropy / Motion Energy
--------------------------------------------------------------------
Sequential frame reading (no random seek) for speed.
Samples SAMPLE_PER_TR evenly-spaced frames per TR, resized to PROC_W×PROC_H.

Metrics per TR:
  spatial_entropy   – mean Shannon entropy (grayscale histogram)
  luminance_mean    – mean pixel intensity  [0-255]
  rms_contrast      – std of pixel intensity
  motion_energy     – mean |frame_t − frame_{t-1}| across consecutive samples
  temporal_entropy  – Shannon entropy of all pixel-diff values within TR
"""

import cv2, numpy as np, pandas as pd, os, time, sys

TR             = 0.752
N_TR           = 900
SAMPLE_PER_TR  = 3          # 3 frames per TR  (~14s/video, 28s total)
PROC_W, PROC_H = 128, 72
N_BINS         = 256
# NOTE: raw stimulus videos are not part of this repo (large binary files).
# Place your own video files under ../videos/ (or edit the paths below).
VIDEOS = {
    "nature": "../videos/nature.mp4",
    "urban":  "../videos/urban.mp4",
}
OUT_DIR = "../data"


def shannon_entropy(arr, lo=0, hi=256):
    counts, _ = np.histogram(arr, bins=N_BINS, range=(lo, hi))
    s = counts.sum()
    if s == 0:
        return 0.0
    p = counts[counts > 0] / s
    return float(-np.dot(p, np.log2(p)))


def extract_metrics(video_name, video_path):
    cap = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS)
    fpt          = fps * TR                          # frames per TR
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Build mapping: frame_index -> TR index
    sample_map = {}
    for tr in range(N_TR):
        for k in range(SAMPLE_PER_TR):
            fidx = int(tr * fpt + (k + 0.5) * fpt / SAMPLE_PER_TR)
            if fidx < total_frames:
                sample_map[fidx] = tr

    # Collect frames per TR
    tr_grays = {tr: [] for tr in range(N_TR)}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    t0 = time.time()
    print(f"[{video_name}] fps={fps:.3f}  fpt={fpt:.2f}  "
          f"samples to read: {len(sample_map)}", flush=True)

    for fidx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if fidx not in sample_map:
            continue
        small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tr_grays[sample_map[fidx]].append(gray)

    cap.release()
    print(f"  frame read done in {time.time()-t0:.1f}s", flush=True)

    # Compute metrics per TR
    results = []
    for tr in range(N_TR):
        grays = tr_grays[tr]
        if not grays:
            results.append({"tr": tr, "spatial_entropy": np.nan,
                             "luminance_mean": np.nan, "rms_contrast": np.nan,
                             "motion_energy": np.nan, "temporal_entropy": np.nan})
            continue

        sp_ents   = [shannon_entropy(g.ravel()) for g in grays]
        lums      = [g.mean()  for g in grays]
        contrasts = [g.std()   for g in grays]

        diffs = []
        for i in range(1, len(grays)):
            diffs.append(np.abs(grays[i] - grays[i-1]).ravel())

        if diffs:
            all_diffs = np.concatenate(diffs)
            mot_e   = float(np.mean([d.mean() for d in diffs]))
            tmp_ent = shannon_entropy(all_diffs)
        else:
            mot_e   = np.nan
            tmp_ent = np.nan

        results.append({
            "tr":               tr,
            "spatial_entropy":  float(np.mean(sp_ents)),
            "luminance_mean":   float(np.mean(lums)),
            "rms_contrast":     float(np.mean(contrasts)),
            "motion_energy":    mot_e,
            "temporal_entropy": tmp_ent,
        })

    df = pd.DataFrame(results)
    out = os.path.join(OUT_DIR, f"{video_name}_visual_temporal.tsv")
    df.to_csv(out, sep="\t", index=False)
    print(f"  Saved → {out}  (total {time.time()-t0:.1f}s)", flush=True)
    return df


if __name__ == "__main__":
    t_all = time.time()
    for name, path in VIDEOS.items():
        extract_metrics(name, path)
    print(f"\nStep 1 done. Total time: {time.time()-t_all:.1f}s")
