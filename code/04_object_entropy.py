"""
Object Entropy - Checkpointed Version
Processes N_CHUNK TRs per run, saves progress, resumes automatically.
Run repeatedly until "COMPLETE" appears.
"""

import cv2, numpy as np, pandas as pd, os, sys, time
from scipy.stats import entropy as scipy_entropy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────
YOLO8_MODEL   = "yolov8n.pt"
CONF_THRESH   = 0.25
SAMPLE_PER_TR = 2          # reduced from 3 for speed
TR            = 0.752
N_TR          = 900
PROC_W        = 416        # smaller than 640 for speed
N_CHUNK       = 120        # TRs per bash call (~35s on CPU)

# NOTE: raw stimulus videos are not part of this repo (large binary files).
# Place your own video files under ../videos/ (or edit the paths below).
VIDEOS = {
    "nature": "../videos/nature.mp4",
    "urban":  "../videos/urban.mp4",
}
OUT_DIR   = "../data"
CKPT_DIR  = "../data/.ckpt"
os.makedirs(CKPT_DIR, exist_ok=True)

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
N_CLASSES = len(COCO_CLASSES)


def load_model():
    from ultralytics import YOLO
    model = YOLO(YOLO8_MODEL)
    model.conf = CONF_THRESH
    return model


def build_sample_map(fps, total):
    fpt = fps * TR
    sample_map = {}
    for tr in range(N_TR):
        for k in range(SAMPLE_PER_TR):
            fi = int(tr * fpt + (k + 0.5) * fpt / SAMPLE_PER_TR)
            if fi < total:
                sample_map.setdefault(fi, []).append(tr)
    return sample_map, fpt


def process_chunk(video_name, video_path, model, tr_start, tr_end):
    """Process TRs [tr_start, tr_end) and return scores array."""
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_map, fpt = build_sample_map(fps, total)

    # Frame range for this chunk
    fi_start = int(tr_start * fpt)
    fi_end   = int(tr_end   * fpt + fpt)  # a bit past last TR

    chunk_scores = np.zeros((tr_end - tr_start, N_CLASSES), dtype=np.float32)
    chunk_ndet   = np.zeros(tr_end - tr_start, dtype=int)

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fi_start - 1))
    fi = fi_start
    while fi < min(fi_end, total):
        ret, frame = cap.read()
        if not ret:
            break
        if fi in sample_map:
            for tr in sample_map[fi]:
                if tr_start <= tr < tr_end:
                    frame_r = cv2.resize(frame, (PROC_W, int(PROC_W * 9/16)))
                    results = model(frame_r, verbose=False, imgsz=PROC_W)[0]
                    if results.boxes is not None and len(results.boxes):
                        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
                        confs   = results.boxes.conf.cpu().numpy()
                        for cid, conf in zip(cls_ids, confs):
                            if 0 <= cid < N_CLASSES:
                                chunk_scores[tr - tr_start, cid] += float(conf)
                        if confs.sum() > 0:
                            chunk_ndet[tr - tr_start] += 1
        fi += 1
    cap.release()
    return chunk_scores, chunk_ndet


def finalize(video_name):
    """Merge all chunk checkpoints and compute entropy."""
    all_scores = np.zeros((N_TR, N_CLASSES), dtype=np.float32)
    all_ndet   = np.zeros(N_TR, dtype=int)

    for tr_start in range(0, N_TR, N_CHUNK):
        tr_end = min(tr_start + N_CHUNK, N_TR)
        path   = os.path.join(CKPT_DIR, f"{video_name}_{tr_start:04d}.npz")
        d = np.load(path)
        all_scores[tr_start:tr_end] = d["scores"]
        all_ndet[tr_start:tr_end]   = d["ndet"]

    row_sums  = all_scores.sum(axis=1, keepdims=True)
    no_detect = (row_sums.ravel() == 0)
    row_sums[no_detect] = 1.0
    probs     = all_scores / row_sums
    H_object  = scipy_entropy(probs, axis=1, base=2)
    H_object[no_detect] = np.nan

    dominant_class = np.argmax(probs, axis=1)
    dominant_name  = [COCO_CLASSES[i] for i in dominant_class]

    df = pd.DataFrame({
        "tr":             range(N_TR),
        "object_entropy": H_object,
        "n_detections":   all_ndet,
        "dominant_class": dominant_name,
    })
    out_tsv = os.path.join(OUT_DIR, f"{video_name}_object_entropy.tsv")
    df[["tr","object_entropy","n_detections","dominant_class"]].to_csv(
        out_tsv, sep="\t", index=False)
    np.save(os.path.join(OUT_DIR, f"{video_name}_object_probs.npy"), probs)
    print(f"  [{video_name}] Saved → {out_tsv}")
    print(f"  H_object mean={np.nanmean(H_object):.3f} bits  no-detect: {no_detect.sum()}/{N_TR}")
    return df, probs


def visualize(results):
    time_axis = np.arange(N_TR) * TR
    COLORS = {"nature": "#2ca25f", "urban": "#e34a33"}
    kernel  = np.ones(21) / 21

    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    fig.suptitle("Object Entropy Time Series (TR=0.752s, N=900)", fontsize=13)
    for (name, df, _), ax in zip(results, axes):
        vals = df["object_entropy"].values
        ax.plot(time_axis, vals, color=COLORS[name], lw=0.6, alpha=0.4)
        sm = np.convolve(np.where(np.isnan(vals), 0, vals), kernel, mode="same")
        ax.plot(time_axis, sm, color=COLORS[name], lw=2.2, label=f"{name} (smoothed)")
        ax.set_ylabel("H_object (bits)", fontsize=9)
        ax.set_title(f"{name}  |  mean={np.nanmean(vals):.3f} bits", fontsize=10)
        ax.legend(fontsize=8, loc="upper right"); ax.grid(True, alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_object_entropy_ts.png"), dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Object Class Probability – Mean over Entire Stimulus", fontsize=13)
    for ax, (name, df, probs) in zip(axes, results):
        mean_p = np.nanmean(probs, axis=0)
        top20  = np.argsort(mean_p)[::-1][:20]
        ax.barh(range(20), mean_p[top20][::-1], color=COLORS[name], alpha=0.8)
        ax.set_yticks(range(20))
        ax.set_yticklabels([COCO_CLASSES[i] for i in top20][::-1], fontsize=9)
        ax.set_xlabel("Mean probability"); ax.set_title(name, fontsize=11)
        ax.grid(True, alpha=0.2, axis="x")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_object_class_dist.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Figures saved.")


# ── Main loop ─────────────────────────────────────────────────────────
print(f"=== Object Entropy (chunked) ===  chunk={N_CHUNK} TRs", flush=True)
t0_total = time.time()
model = load_model()
print("Model loaded.", flush=True)

all_done = True
for video_name, video_path in VIDEOS.items():
    video_done = True
    for tr_start in range(0, N_TR, N_CHUNK):
        tr_end  = min(tr_start + N_CHUNK, N_TR)
        ckpt    = os.path.join(CKPT_DIR, f"{video_name}_{tr_start:04d}.npz")
        if os.path.exists(ckpt):
            print(f"  [{video_name}] TR {tr_start:3d}-{tr_end:3d}  already done ✓", flush=True)
            continue

        print(f"  [{video_name}] TR {tr_start:3d}-{tr_end:3d}  processing …", flush=True)
        t0 = time.time()
        scores, ndet = process_chunk(video_name, video_path, model, tr_start, tr_end)
        np.savez(ckpt, scores=scores, ndet=ndet)
        elapsed = time.time() - t0
        print(f"    done in {elapsed:.1f}s  → checkpoint saved", flush=True)

        # Stop after one chunk to stay within timeout
        video_done = False
        all_done   = False
        break

    if not video_done:
        break

# Check if all chunks done for all videos
truly_done = all(
    all(os.path.exists(os.path.join(CKPT_DIR, f"{vn}_{tr:04d}.npz"))
        for tr in range(0, N_TR, N_CHUNK))
    for vn in VIDEOS
)

if truly_done:
    print("\nAll chunks complete — finalizing …", flush=True)
    results = []
    for vn in VIDEOS:
        df, probs = finalize(vn)
        results.append((vn, df, probs))
    visualize(results)
    print(f"\nCOMPLETE in {time.time()-t0_total:.1f}s total", flush=True)
else:
    done_chunks = sum(
        1 for vn in VIDEOS
        for tr in range(0, N_TR, N_CHUNK)
        if os.path.exists(os.path.join(CKPT_DIR, f"{vn}_{tr:04d}.npz"))
    )
    total_chunks = len(VIDEOS) * len(range(0, N_TR, N_CHUNK))
    print(f"\nProgress: {done_chunks}/{total_chunks} chunks done. Run again to continue.", flush=True)
