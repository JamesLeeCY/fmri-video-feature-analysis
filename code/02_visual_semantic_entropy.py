"""
Step 2: Visual Semantic Entropy
---------------------------------
Method: HOG (Histogram of Oriented Gradients) + LAB Color Pyramid
        → 2004-dim L2-normalised feature vector per TR (middle frame)

NOTE: This script implements the semantic feature extraction using
OpenCV's HOG descriptor + spatial LAB color pyramid as a semantic proxy.
If PyTorch / CLIP becomes available, replace extract_feature() with the
CLIP vision encoder for true semantic embeddings.

CLIP-based version (requires torch + transformers):
    from transformers import CLIPProcessor, CLIPModel
    model  = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    inputs = processor(images=frame_rgb, return_tensors="pt")
    feat   = model.get_image_features(**inputs)
    feat   = feat / feat.norm(dim=-1, keepdim=True)

Output metrics per TR:
  semantic_change      – cosine distance to previous TR embedding (0=identical)
  semantic_entropy_w   – Shannon entropy of pairwise cosine similarities
                         within ±WINDOW_HALF TR sliding window
"""

import cv2
import numpy as np
import pandas as pd
import os, time

TR           = 0.752
N_TR         = 900
WINDOW_HALF  = 5        # ±5 TRs for sliding-window semantic entropy
N_BINS       = 16       # colour histogram bins per channel
# NOTE: raw stimulus videos are not part of this repo (large binary files).
# Place your own video files under ../videos/ (or edit the paths below).
VIDEOS = {
    "nature": "../videos/nature.mp4",
    "urban":  "../videos/urban.mp4",
}
OUT_DIR = "../data"


def build_hog():
    return cv2.HOGDescriptor(
        _winSize=(64, 64), _blockSize=(16, 16),
        _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9
    )


def extract_feature(frame_bgr, hog):
    """Return 2004-dim L2-normalised feature vector."""
    img64   = cv2.resize(frame_bgr, (64, 64))
    gray64  = cv2.cvtColor(img64, cv2.COLOR_BGR2GRAY)
    hog_feat = hog.compute(gray64).ravel()              # 1764 dims

    lab = cv2.cvtColor(img64, cv2.COLOR_BGR2Lab).astype(np.float32)
    regions = [lab,
               lab[:32, :32], lab[:32, 32:],
               lab[32:, :32], lab[32:, 32:]]
    color_feat = []
    for reg in regions:
        for ch in range(3):
            h, _ = np.histogram(reg[:, :, ch].ravel(),
                                bins=N_BINS, range=(0, 256))
            color_feat.append(h)
    color_feat = np.concatenate(color_feat).astype(np.float32)   # 240 dims

    feat = np.concatenate([hog_feat, color_feat])
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-8)


def cosine_sim(a, b):
    return float(np.dot(a, b))   # vectors already L2-normalised


def run(video_name, video_path):
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS)
    fpt   = fps * TR
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hog   = build_hog()

    mid_idx = {int(tr * fpt + fpt / 2): tr for tr in range(N_TR)}
    mid_set = set(mid_idx.keys())
    embeddings = np.zeros((N_TR, 2004), dtype=np.float32)

    t0 = time.time()
    print(f"[{video_name}] extracting features …", flush=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for fi in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if fi in mid_set:
            embeddings[mid_idx[fi]] = extract_feature(frame, hog)
    cap.release()

    # ── semantic change ──────────────────────────────────────────────────
    sem_change = [np.nan]
    for i in range(1, N_TR):
        sem_change.append(1.0 - cosine_sim(embeddings[i], embeddings[i - 1]))

    # ── sliding-window semantic entropy ──────────────────────────────────
    def win_entropy(i):
        lo, hi = max(0, i - WINDOW_HALF), min(N_TR, i + WINDOW_HALF + 1)
        W = embeddings[lo:hi]
        sims = [cosine_sim(W[j], W[k])
                for j in range(len(W)) for k in range(j + 1, len(W))]
        if not sims:
            return np.nan
        counts, _ = np.histogram(sims, bins=20, range=(0, 1))
        s = counts.sum()
        if s == 0:
            return np.nan
        p = counts[counts > 0] / s
        return float(-np.dot(p, np.log2(p)))

    sem_entropy = [win_entropy(i) for i in range(N_TR)]

    df = pd.DataFrame({"tr":                  range(N_TR),
                       "semantic_change":      sem_change,
                       "semantic_entropy_w":   sem_entropy})
    out = os.path.join(OUT_DIR, f"{video_name}_semantic.tsv")
    df.to_csv(out, sep="\t", index=False)
    np.save(os.path.join(OUT_DIR, f"{video_name}_hog_embeddings.npy"), embeddings)
    print(f"  Saved → {out}  ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    for name, path in VIDEOS.items():
        run(name, path)
    print("Step 2 done.")
