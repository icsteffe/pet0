# b06 — DINOv2 on real Luma frames (and transfer from phone photos)

| | |
|---|---|
| Track | b (deep learning), with a01/a02 on the same visits for A vs. B |
| Status | done (dev CV); frozen test still untouched |
| Config | `configs/b06_luma_transfer.yaml`, `--set data.train_on=own|both|extra`, `--set crop=background` (control) |
| Data | `luma_v1` (e05) dev folds; extra training data: `personal_v2` dev photos |
| W&B | groups `b06`, `a01`, `a02` (run names contain `lumav1`) |
| Report | `vergleich.tex`, "Luma-Besuche"; figures `fig_luma_methods`, `fig_luma_coverage` |

## Goal
Does the best dev method (DINOv2 + mask, b03) beat the Luma's own recognition on the same visits?
And does training on phone photos transfer to the top-down camera?

## Setup
- **Detection:** Mask R-CNN (b03) on all 171 Luma frames on GPUhub. A cat was found in every frame
  (16 classified as "dog" from above, caught by the fallback). Median score 0.97; the box covers about
  20 % of the frame. The masks show back and shoulder patterns cleanly.
- **DINOv2 ViT-S/14 + logistic regression** on the masked cat, with three training sets per fold:
  - `own`: the Luma frames of the other folds,
  - `both`: those plus the 181 dev photos,
  - `extra`: photos only (pure transfer).
- **Classic methods**, Luma-only training with mask: a01 (HSV histogram, cat pixels only) and a02
  (dense SIFT BoVW, k = 1024).
- **Control `crop=background`:** the cat's whole box is greyed out and the rest of the frame is
  kept. This shows what the scene alone gives away (lighting, time of day, a tail outside the box).
- The runner scores the Luma's guess on exactly the same validation visits in every fold.

## Results (5-fold CV on 137 dev visits, mean ± std over folds)
| Method | Training data | Acc | Bal. acc | AUC | Acc @ 90 % coverage |
|---|---|---|---|---|---|
| **Petlibro Luma** (own recognition) | – | 0.648 ± 0.109 | 0.673 | – | (cannot abstain) |
| Control: scene only, a01 | Luma | 0.788 ± 0.044 | 0.772 ± 0.051 | 0.828 | 0.811 |
| Control: scene only, DINOv2 | Luma | 0.737 ± 0.056 | 0.717 ± 0.047 | 0.798 | 0.729 |
| Colour histogram (a01, mask) | Luma | 0.867 ± 0.083 | 0.863 ± 0.083 | 0.922 | 0.892 |
| SIFT-BoVW (a02, mask) | Luma | 0.897 ± 0.064 | 0.890 ± 0.065 | 0.972 | 0.934 |
| DINOv2 (mask) | photos only | 0.642 ± 0.059 | 0.695 ± 0.054 | 0.864 | 0.648 |
| **DINOv2 (mask)** | **Luma** | **0.956 ± 0.036** | **0.958 ± 0.030** | **0.992** | **0.975** |
| DINOv2 (mask) | Luma + photos | 0.956 ± 0.036 | 0.957 ± 0.036 | 0.990 | 0.967 |

Per fold, DINOv2 beats the Luma in every fold (0.89–1.00 vs. 0.44–0.75 accuracy).

## Conclusion
- **DINOv2 + mask, trained on Luma frames, reaches 95.6 % accuracy on visits where the Luma reaches
  64.8 %.** At 90 % coverage (10 % to the review queue) it reaches 97.5 %, inside the target zone
  (≥ 95 % at ≤ 10 % abstain), on the dev CV.
- **Phone photos do not transfer:** trained on photos only, DINOv2 is at the Luma's level (0.69).
  The AUC of 0.86 shows the ranking partly transfers but the decision threshold does not. Adding
  photos to the Luma frames neither helps nor hurts. **Luma frames are the training data that
  matters.**
- **Context gives part of it away.** With the cat removed, the scene alone reaches 0.72–0.77. That is
  lighting and time of day: 27 of 33 night visits are Sunny's. On the fixed Luma camera the classic
  methods work far better than on phone photos (0.86 / 0.89 vs. 0.50 / 0.64). Part of that gain is
  probably this context (the lighting also tints the masked fur). DINOv2 stays 24 points above its
  own context control.
- Next:
  1. Run `--final` once on the frozen test set (34 visits) for DINOv2 (Luma) and a02, with the Luma on
     the same visits.
  2. Check day vs. night separately (the context confound).
  3. Sync more visits and freeze `luma_v2`.
  4. Calibrate and set the abstain threshold for the service.
