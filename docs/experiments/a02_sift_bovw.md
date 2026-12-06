# a02 — SIFT + Bag of Visual Words

| | |
|---|---|
| Track | a (classic CV) |
| Status | done |
| Config | `configs/a02_sift_bovw.yaml` (`--set detector=dense k=1024 crop=mask`) |
| Data | splits `personal_v2`, 5-fold CV on dev; test untouched |
| W&B | group `a02` |
| Report | `a_klassische_cv.tex`, "SIFT und Bag of Visual Words" |

## Goal
The classic pipeline from IDEAS.md (SIFT + Bag-of-Words + k-means), measured the same way as b01, so
classic CV and deep learning can be compared directly.

## Setup
- OpenCV SIFT on grayscale (longest side 512 px): either detected keypoints or a dense grid every
  12 px (keypoint size 18). RootSIFT normalisation. Descriptors are cached per image.
- The vocabulary is MiniBatchKMeans with k words, **fitted inside each fold on the training images
  only** (300 descriptors sampled per image). Word histograms use tf-idf and L1 normalisation.
- Classifier: `AdditiveChi2Sampler` + logistic regression (C = 1, balanced), approximating a χ²-kernel SVM.
- Local CPU, about 2 min for a cold descriptor cache.

## Results (5-fold CV on dev)
| Variant | Acc | Bal. acc | AUC |
|---|---|---|---|
| keypoints, k = 256 | 0.514 ± 0.134 | 0.492 ± 0.126 | 0.483 |
| dense, k = 64 | 0.545 ± 0.161 | 0.544 ± 0.174 | 0.579 |
| dense, k = 256 | 0.618 ± 0.130 | 0.599 ± 0.144 | 0.664 |
| **dense, k = 1024** | **0.701 ± 0.105** | **0.667 ± 0.132** | **0.664** |
| dense, k = 1024, crop = box | 0.646 ± 0.094 | 0.594 ± 0.114 | 0.626 |
| **dense, k = 1024, crop = mask** (keypoints on cat pixels only) | 0.696 ± 0.072 | 0.642 ± 0.108 | **0.770** |

## Conclusion
- Keypoint SIFT is at chance. Most keypoints land on the background (furniture, plants), and SIFT
  ignores colour, the cats' strongest difference (calico/tortie patch layout).
- A dense grid and a larger vocabulary help (0.667 balanced accuracy at k = 1024), but this is still
  below the colour histogram (0.720) and far below DINOv2 (0.953).
- On background-free cats (b03, `crop=mask`) balanced accuracy drops slightly (0.642) but the AUC
  rises (0.664 → 0.770). Unlike the colour histogram, which falls to chance there, SIFT texture carries
  real cat signal. It is the best classic result on cat pixels only, still about 33 points below DINOv2
  with mask (0.971).
- Classic CV with global features does not reach the goal. If track A continues, it needs *spatial*
  information about where the patches are (a03 HOG, or the c04 patch map), not more histogram variants.
