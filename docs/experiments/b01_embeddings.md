# b01 — Frozen embeddings + linear probe / kNN

| | |
|---|---|
| Track | b (deep learning) |
| Status | done (2026-12-03) |
| Config | `configs/b01_embedding.yaml` (`--set backbone=... head=knn k=5`) |
| Data | splits `personal_v2` (v1 numbers in e03), 5-fold CV on dev; test untouched |
| W&B | group `b01` → v2: [ResNet-50](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/gloo51sz), [kNN](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/9t9bbbn4), [CLIP](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/nu3fr1pu), [DINOv2](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/2uwmzu5l) |
| Report | `b_deep_learning.tex`, "Eingefrorene Embeddings" |

## Goal
How far do pretrained features get without any training of the backbone? This is the direct
counterpart to the classic pipelines a01/a02 and decides whether fine-tuning (b02) is needed at all.

## Setup
- `timm` backbone with its own eval transform and `num_classes=0`, so the output is the pooled feature.
  Features are cached per image in `outputs/cache/`.
- Heads: logistic regression (standardised features, `class_weight=balanced`, C = 1), or cosine kNN
  (k = 5, distance-weighted).
- ResNet-50 and CLIP ran locally on the CPU (~1 min per backbone). DINOv2 (518 px input) ran on the GPUhub A16
  (~1 min including the download). Features are cached, so reruns with another head or split take seconds.

## Results (personal_v2, 5-fold CV on dev, mean ± std)
| Run | Acc | Bal. acc | AUC | Acc @ 90 % coverage |
|---|---|---|---|---|
| e02 majority (floor) | 0.591 ± 0.011 | 0.500 | 0.500 | 0.591 |
| a01 HSV histogram | 0.736 ± 0.129 | 0.720 ± 0.146 | 0.846 | 0.765 |
| b01 ResNet-50 (`resnet50.a1_in1k`) + logreg | 0.714 ± 0.156 | 0.686 ± 0.174 | 0.819 | 0.734 |
| b01 ResNet-50 + kNN (k = 5) | 0.668 ± 0.115 | 0.672 ± 0.117 | 0.731 | 0.702 |
| b01 CLIP ViT-B/32 (`laion2b`) + logreg | 0.795 ± 0.066 | 0.777 ± 0.094 | 0.844 | 0.820 |
| **b01 DINOv2 ViT-S/14 (`lvd142m`) + logreg** | **0.961 ± 0.065** | **0.953 ± 0.084** | **0.987** | **0.963** |

On personal_v1 (leaky, see e03), CLIP looked like 0.885 and DINOv2 like 0.982.

## Conclusion
- **DINOv2 is in a different league:** 95 % balanced accuracy without any fine-tuning, while CLIP and
  ResNet-50 sit near the colour histogram. Self-supervised DINOv2 features keep fine instance
  detail (fur pattern), while CLIP and ImageNet features are tuned to the *category* "cat",
  which is the same for both cats.
- ImageNet ResNet-50 doesn't beat the colour histogram, so generic features alone aren't enough.
- Open doubt: DINOv2 may partly use background (places where only one cat was photographed).
  Check with b03 (cat crop) and b04 (attention / Grad-CAM) before trusting it.
- Next: b03 cat crop as an ablation for DINOv2 and a01, then decide whether b02 fine-tuning is needed.
  The A track goes on with a02 (SIFT-BoVW), which is the fair classic counterpart.
