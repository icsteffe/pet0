# b03 — Detector crop: does the background carry the signal?

| | |
|---|---|
| Track | b (deep learning, shared preprocessing for A and B) |
| Status | done |
| Config | any method config with `--set crop=box` or `--set crop=mask`; detections via `python -m sunnynui.vision.detect` |
| Data | splits `personal_v2`, 5-fold CV on dev; test untouched |
| W&B | runs stay in their method's group (`a01`, `a02`, `b01`), with `crop<mode>` in the run name |
| Report | `b_deep_learning.tex`, "Katzen-Ausschnitt mit Detektor" |

## Goal
Every method so far saw the whole photo: bed, sofa, cat tree, window. Each cat has favourite spots, so a
classifier can learn *where* a photo was taken instead of *which cat* is in it. On Luma frames the
background is always the same litter box, so any background shortcut is worthless there. Question:
how much of each method's accuracy survives when only the cat is visible?

## Setup
- **Detector:** torchvision Mask R-CNN ResNet-50-FPN v2 (COCO weights). The image is EXIF-rotated and
  scaled to 1024 px. The best "cat" detection with score ≥ 0.5 is kept ("dog" only as a fallback).
  Box (relative coordinates) and mask are stored in `data/derived/detections/` (gitignored). Ran once
  on GPUhub (A16): 277 photos in under 2 minutes.
- **Crop modes** (`vision/detect.py:apply_crop`), applied to the full-resolution image *before*
  downscaling to the method's `max_side`:
  - `none`: whole photo (all earlier results).
  - `box`: cut to the cat's box + 10 % margin; some background remains around the cat.
  - `mask`: as `box`, with all non-cat pixels set to a neutral grey (ImageNet mean).
- With `mask`, a01 builds its histogram from cat pixels only, and a02 places keypoints on cat pixels
  only. Otherwise the grey fill would count as a colour or texture, and its share depends on the
  cat's size.
- **Detection quality:** a cat was found in 276 of 277 photos (one Nui photo has none and stays
  uncropped; one was detected as "dog"). The median score is 0.996. In 35 single-cat photos the
  detector reports a second cat, but a contact sheet shows these are almost always a duplicate
  detection of the same curled-up or partly hidden cat, not a second animal. A few boxes cover only
  part of the cat. The simple "highest score" rule was kept.

## Results (5-fold CV on dev, mean ± std over folds)
| Method | Crop | Acc | Bal. acc | AUC |
|---|---|---|---|---|
| a01 colour histogram HSV | none | 0.736 ± 0.129 | 0.720 ± 0.146 | 0.846 |
| a01 colour histogram HSV | box | 0.719 ± 0.106 | 0.675 ± 0.119 | 0.825 |
| a01 colour histogram HSV | mask | 0.564 ± 0.118 | **0.501 ± 0.119** | 0.450 |
| a02 dense SIFT BoVW k=1024 | none | 0.701 ± 0.105 | 0.667 ± 0.132 | 0.664 |
| a02 dense SIFT BoVW k=1024 | box | 0.646 ± 0.094 | 0.594 ± 0.114 | 0.626 |
| a02 dense SIFT BoVW k=1024 | mask | 0.696 ± 0.072 | **0.642 ± 0.108** | **0.770** |
| b01 DINOv2 ViT-S/14 + log. reg. | none | 0.961 ± 0.065 | 0.953 ± 0.084 | 0.987 |
| b01 DINOv2 ViT-S/14 + log. reg. | box | 0.956 ± 0.028 | 0.951 ± 0.028 | 0.993 |
| b01 DINOv2 ViT-S/14 + log. reg. | mask | **0.972 ± 0.035** | **0.971 ± 0.035** | **1.000** |

DINOv2 + mask, accuracy at reduced coverage: 1.000 at 80 %, 0.994 at 90 %, 0.976 at 95 %.

## Conclusion
- **The colour histogram never measured fur colour.** On cat pixels only, a01 is at chance (0.50).
  Its 0.72 came from the background: where each cat likes to sit. The two calico/tortie cats have
  the same colour *distribution*; they differ in where the patches are, which a global histogram
  cannot see.
- **DINOv2 does not rely on the background.** Without background it gets slightly better and
  clearly more stable (std 0.084 → 0.035, AUC 1.00). This answers the open question from b01.
- **SIFT keeps a real but weak signal on the cat alone.** a02 with mask reaches 0.642 balanced accuracy,
  and its AUC rises from 0.664 to 0.770: the classifier ranks better once the furniture words are gone.
  `box` is worst (0.594): the remaining background strip adds noise words without the shortcut of
  the whole room. Texture is the only classic signal that survives; it is still far from DINOv2.
- Consequence: from now on, **`crop=mask` is the default preprocessing** for comparisons, because it
  matches the Luma setting (constant background). Any new classic method has to show its signal on
  masked cats.
- Next: b04 (Grad-CAM / attention maps) to see *which* fur patches DINOv2 uses. This feeds the
  labelling guide and track C (fur-patch map).
