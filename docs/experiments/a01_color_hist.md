# a01 — Colour histogram + SVM

| | |
|---|---|
| Track | a (classic CV) |
| Status | done (2026-12-03) |
| Config | `configs/a01_color_hist.yaml` (`--set space=lab` for the Lab variant) |
| Data | splits `personal_v2` (v1 numbers in e03), 5-fold CV on dev; test untouched |
| W&B | group `a01` → v2: [HSV](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/jgf1x4ex); v1: [HSV](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/44e8ibib), [Lab](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/e0a5vkuo) |
| Report | `a_klassische_cv.tex`, "Farbhistogramme" |

## Goal
Can fur colour alone tell Sunny and Nui apart? This sets the bar that the texture/shape methods
(a02 SIFT-BoVW, a03 HOG/LBP) have to beat.

## Setup
- The image is resized to a longest side of 512 px and converted to HSV or Lab with OpenCV. A joint 3D
  histogram with 8×4×4 bins (128 dims) is L1-normalised, then square-rooted (Hellinger).
- RBF-SVM (C = 1, `class_weight=balanced`) with sigmoid calibration (`CalibratedClassifierCV`,
  5 internal folds, ensemble), so the output is a probability.
- Runs locally on the CPU, about 35 s for the first run with cold features and a few seconds once
  the features are cached.

## Results (5-fold CV on dev, mean ± std)
| Run | Acc | Bal. acc | AUC | Acc @ 90 % coverage |
|---|---|---|---|---|
| e02 majority (floor) | 0.591 ± 0.011 | 0.500 | 0.500 | 0.591 |
| **a01 HSV 8×4×4 (v2)** | **0.736 ± 0.129** | **0.720 ± 0.146** | **0.846** | 0.765 |
| a01 HSV 8×4×4 (v1) | 0.724 ± 0.093 | 0.686 ± 0.105 | 0.805 | 0.726 |
| a01 Lab 8×4×4 (v1) | 0.624 ± 0.062 | 0.566 ± 0.085 | 0.666 | 0.646 |

Earlier runs in the W&B group used other classifier settings: `SVC(probability=True)` gave 0.756 / 0.701,
and calibration without the ensemble gave 0.701 / 0.657. `probability=True` is deprecated in
scikit-learn 1.9, and the non-ensemble calibration collapsed one fold to "always Sunny" despite an
AUC of 0.91. Only the ensemble version is kept.

## Conclusion
- **Update after b03:** with the histogram built from cat pixels only (`--set crop=mask`), a01 falls to
  chance (bal. acc 0.501 ± 0.119, AUC 0.450; with `box` 0.675). The signal below came from the
  background, not the fur. See [b03](b03_detector_crop.md).
- Colour carries real signal: AUC 0.81 and +14 pp balanced accuracy over the floor. HSV is clearly
  better than Lab with these bins, probably because of the finer hue resolution.
- The variance across folds is large (fold 0 sits at chance in every variant). With ~36 photos per
  fold, one odd group shifts the result a lot. Compare methods per fold, not only by mean.
- Accuracy barely rises when the least confident 10 % are dropped, so the confidence is not useful
  for abstaining yet.
- Colour alone won't reach 95 %. The Luma's IR night frames carry no colour at all, so the A track
  needs texture/shape (a02, a03). Next: **b01** (embeddings, fast and decisive), then the a02 sweep.
