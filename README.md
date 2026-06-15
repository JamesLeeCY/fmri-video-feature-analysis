# fMRI Naturalistic Video Feature Analysis: Nature vs. Urban

Quantitative comparison of low-level visual, temporal, semantic, and object-level
information content between two naturalistic video stimuli ("nature" and "urban"),
intended as feature regressors for fMRI naturalistic-viewing analyses.

Each video was sampled at the scanner's repetition time (**TR = 0.752 s**, **N = 900 TRs**,
≈ 11.3 minutes), and four complementary entropy/energy metrics were extracted per TR:

| Metric | Symbol | What it captures |
|---|---|---|
| Spatial Entropy | `H_spatial` | Shannon entropy of the grayscale luminance histogram — overall visual complexity of a frame |
| Motion Energy | `ME` | Mean absolute pixel-wise difference between consecutive sampled frames — amount of motion |
| Temporal Entropy | `H_temporal` | Shannon entropy of the frame-to-frame pixel-difference distribution — unpredictability of motion |
| Semantic Change / Entropy | `semantic_change`, `semantic_entropy_w` | HOG + LAB color-pyramid embedding distance (cosine) within a sliding window — how much the scene's content changes |
| Object Entropy | `H_object` | Shannon entropy of the YOLOv8n (COCO, 80 classes) detection-probability distribution — diversity of object categories present |

## Pipeline

The analysis is organized as a 5-step pipeline (see [`code/`](code/)):

1. **[`01_visual_temporal_entropy.py`](code/01_visual_temporal_entropy.py)** — reads each video frame-by-frame, samples 3 frames per TR (resized to 128×72), and computes spatial entropy, luminance, RMS contrast, motion energy, and temporal entropy. Output: `data/{video}_visual_temporal.tsv`.

2. **[`02_visual_semantic_entropy.py`](code/02_visual_semantic_entropy.py)** — extracts a 2004-dim HOG + LAB color-pyramid feature vector from the middle frame of each TR, then computes cosine-distance-based semantic change and a sliding-window (±5 TR) semantic entropy. Output: `data/{video}_semantic.tsv` (+ raw embeddings, not included in repo — see [Data not included](#data-not-included)).

3. **[`03_merge_and_visualize.py`](code/03_merge_and_visualize.py)** — merges steps 1–2 into `data/{video}_all_metrics.tsv` and produces an exploratory 5-metric time series / violin / spectrum / correlation figure set.

4. **[`04_object_entropy.py`](code/04_object_entropy.py)** — runs YOLOv8n (COCO, 80 classes) on 2 sampled frames per TR (416 px), accumulates per-class detection confidence, and converts the normalized class-probability vector into Shannon entropy (`H_object`). Checkpointed/chunked so it can resume across long CPU runs. Output: `data/{video}_object_entropy.tsv` (+ `data/{video}_object_probs.npy`, not included in repo).

5. **[`05_generate_results.py`](code/05_generate_results.py)** — combines spatial entropy, motion energy, temporal entropy, and object entropy into the final figures (`results/figures/fig1`–`fig5`) and `results/summary_statistics.tsv`, including Welch's t-tests and Cohen's *d* for the nature-vs-urban comparison.

### Reproducing the analysis

```bash
pip install -r requirements.txt

# Place your own stimulus videos here (not included in this repo):
#   videos/nature.mp4
#   videos/urban.mp4

cd code
python 01_visual_temporal_entropy.py
python 02_visual_semantic_entropy.py
python 03_merge_and_visualize.py
python 04_object_entropy.py        # rerun until it prints "COMPLETE"
python 05_generate_results.py
```

## Results

### 1. Time series of low-level visual features

![Time series](results/figures/fig1_timeseries.png)

### 2. Distribution comparison (nature vs. urban)

![Violin plots](results/figures/fig2_violin.png)

### 3. Power spectral density

![Power spectrum](results/figures/fig3_spectrum.png)

### 4. Inter-metric correlations

![Correlation matrices](results/figures/fig4_correlation.png)

### 5. Object entropy deep-dive (YOLOv8n / COCO)

![Object entropy](results/figures/fig5_object_entropy.png)

### Summary statistics

Welch's *t*-test and Cohen's *d* for nature vs. urban (`results/summary_statistics.tsv`):

| Metric | Nature (mean ± SD) | Urban (mean ± SD) | *t* | *p* | Cohen's *d* |
|---|---|---|---|---|---|
| Spatial Entropy (`H_spatial`) | 6.360 ± 2.275 | 6.583 ± 2.361 | −2.04 | 0.042 | 0.10 (negligible) |
| Motion Energy (`ME`) | 1.012 ± 2.594 | 3.775 ± 4.976 | −14.76 | < .001 | 0.70 (medium–large) |
| Temporal Entropy (`H_temporal`) | 1.477 ± 0.721 | 1.902 ± 1.187 | −9.18 | < .001 | 0.43 (medium) |
| Object Entropy (`H_object`) | 0.033 ± 0.156 | 0.822 ± 0.436 | −39.69 | < .001 | 2.41 (very large) |

### Key findings

- **Object diversity is the strongest discriminator.** The urban stimulus contains a far more diverse and frequently-detected set of object categories (people, vehicles, signage, etc.), driving an extremely large effect size (*d* ≈ 2.4) on object entropy. The nature stimulus has almost no detections (`H_object` ≈ 0, near-zero entropy most of the time).
- **Urban scenes have more and less predictable motion.** Motion energy and temporal entropy are both significantly higher in the urban video (medium–large effects), consistent with more independently-moving elements (traffic, pedestrians, camera motion) vs. the comparatively smooth, continuous motion in nature scenes.
- **Low-level spatial complexity is similar between conditions.** Spatial entropy differs only marginally (*d* ≈ 0.10), suggesting that pixel-level luminance complexity alone does not strongly separate the two stimulus categories — the differences are mainly driven by *what* is moving and *what kind of objects* are present, not raw image statistics.

## Repository structure

```
fmri-video-feature-analysis/
├── code/                          # 5-step analysis pipeline (see above)
├── data/                          # per-TR time series (TSV) for each video
│   ├── {video}_visual_temporal.tsv    # spatial entropy, motion energy, temporal entropy, luminance, contrast
│   ├── {video}_semantic.tsv           # semantic change & sliding-window semantic entropy (HOG+LAB)
│   ├── {video}_all_metrics.tsv        # steps 1+2 merged
│   └── {video}_object_entropy.tsv     # YOLOv8n object entropy, detection count, dominant class
├── results/
│   ├── figures/                   # fig1–fig5 (see Results above)
│   ├── {video}_results.tsv        # spatial/motion/temporal/object entropy merged per TR
│   └── summary_statistics.tsv     # nature vs. urban t-tests / Cohen's d
└── docs/
    ├── fMRI_Video_Feature_Analysis_Report.docx   # full written report
    ├── Elevator_Pitch_Deck.pptx                  # 6-slide summary deck
    └── pitch_preview/                            # slide images for quick preview
```

## Data not included

To keep this repository lightweight, the following large/derived files are **not** tracked
(see [`.gitignore`](.gitignore)) and can be regenerated by re-running the pipeline against
your own copies of the source videos:

- Raw stimulus videos (`videos/*.mp4`)
- HOG embedding arrays (`*_hog_embeddings.npy`)
- YOLO per-class probability arrays (`*_object_probs.npy`)
- YOLOv8n model weights (`yolov8n.pt`, auto-downloaded by `ultralytics`)
- Object-entropy checkpoint cache (`data/.ckpt/`)

## Tech stack

Python · OpenCV · NumPy / pandas · SciPy · Matplotlib · Ultralytics YOLOv8n (COCO)
