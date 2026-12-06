# e03 — Same-session leak and splits personal_v2 (and the first GPUhub job)

| | |
|---|---|
| Track | e (data / infrastructure) |
| Status | done (2026-12-03) |
| Code | `src/sunnynui/experiments/features.py`, `dataset.py` (`--link-embeddings`), `scripts/gpuhub.py` |
| Data | new frozen split `data/splits/personal_v2.csv` (v1 kept, superseded) |
| W&B | DINOv2 on v1: [run](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/0700w4i3); all baselines re-run on v2 (see a01, b01) |
| Report | `daten.tex` (Aufteilung und Datenlecks), `methodik.tex` (Rechenumgebung) |

## Goal
1. Prove the GPUhub path end to end: sync, install, push data, run on the A16, log to W&B, pull results.
2. Explain why DINOv2 scored 98.3 % on personal_v1 while CLIP scored 89.5 %.

## Setup
- GPUhub: `sync --env`, then `pip install --user uv && uv sync --python 3.12 --group train --group dl`
  (torch 2.15.0+cu132, `cuda.is_available() == True` on the NVIDIA A16), then `push` the three
  class folders + splits. Only labelled photos were pushed, not `my_pets/`. b01 DINOv2 ran through
  `scripts.compute` in about 1 min, including the model download.
- Leak check: for each validation photo, find its nearest *training* photo (cosine on DINOv2
  features), then inspect contact sheets of the pairs by similarity band.

## Results
- **Leak:** 20 of 181 validation photos had a training twin with cosine > 0.9. The pairs are the
  same moment with slightly different framing (same curled-up pose, same window sill), which the dHash
  grouping of e02 missed. Down to ~0.78, all inspected pairs were the same session. Between 0.70 and
  0.76 the pairs were mixed, with some different occasions.
- **Fix:** `personal_v2` also links photos with DINOv2 cosine ≥ 0.78. That gives 137 groups (v1: 233),
  49 with more than one photo, the largest still 12 (no runaway chaining), and balanced folds (36–37).
  The v1 test split was never scored, so replacing it is legitimate.

| Method (bal. acc, 5-fold CV) | personal_v1 | **personal_v2** |
|---|---|---|
| majority | 0.500 | 0.500 |
| a01 HSV histogram | 0.686 | 0.720 |
| b01 ResNet-50 + logreg | 0.773 | 0.686 |
| b01 ResNet-50 + kNN | 0.791 | 0.672 |
| b01 CLIP + logreg | 0.885 | 0.777 |
| b01 DINOv2 + logreg | 0.982 | 0.953 |

## Conclusion
- The leak inflated deep features by ~10 pp. kNN, a pure look-alike search, suffered most.
  Colour histograms barely changed. All numbers from now on are on **personal_v2**.
- DINOv2 stays at 95 % without same-session twins. That is plausible (fine-grained instance
  features, e.g. fur patterns), but it could still use background cues. To check: b03 (cat crop)
  and b04 (Grad-CAM).
- For Luma data this is "split by visit", plus a check that consecutive visits of one cat don't
  look like twins across splits. Run the same nearest-neighbour check there.
- GPUhub works. `exec` (unlike `run`) doesn't put `~/.local/bin` on the PATH, so use
  `~/.local/bin/uv` there.
