# Experiments

One note per experiment, named `<id>_<slug>.md`, from [`_template.md`](_template.md). The ID is
also the W&B **group** and tag, and the prefix of the config in `configs/`. Notes are in English.
Once a result is final, its chapter in the German report (`docs/report/include/`) is updated.

Tracks, each numbered on its own:

| Prefix | Track | Report chapter |
|---|---|---|
| `e` | data, tooling, shared infrastructure | `daten.tex`, `methodik.tex` |
| `a` | A: classic computer vision | `a_klassische_cv.tex` |
| `b` | B: deep learning | `b_deep_learning.tex` |
| `c` | C: 3D reconstruction | `c_3d_rekonstruktion.tex` |

**All results on personal photos are a dev benchmark.** The project's success criteria are measured
on the frozen Luma test set (CLAUDE.md, gate 2) once Luma data exists.

## Index

| ID | Topic | Status | Headline result |
|---|---|---|---|
| [e01](e01_labelling.md) | Labelling personal photos | done | 134 Sunny / 93 Nui / 50 together |
| [e02](e02_splits_tracking.md) | Manifest, leak-free splits, W&B tracking, majority baseline | done | floor: acc 0.591, bal. acc 0.500 |
| [e03](e03_session_leak.md) | Same-session leak → splits personal_v2; first GPUhub job | done | leak inflated deep features ~10 pp |
| [e04](e04_luma_visits.md) | Luma visits: read-only sync from the Petlibro cloud + per-visit labelling | done | 174 labelled (103 Sunny / 68 Nui / 3 unknown); **Luma itself: acc 0.620**, Sunny recall 0.50 |
| [e05](e05_luma_splits.md) | Frozen Luma splits: test = most recent 20 % (34 visits), dev 5 folds, visits <15 min apart grouped | done | Luma itself: 0.650 dev / 0.500 test |
| [a01](a01_color_hist.md) | Colour histogram + SVM | done | HSV: bal. acc 0.720 ± 0.146 full image, **0.501 on cat pixels only** (b03): it learned the background |
| [a02](a02_sift_bovw.md) | SIFT + Bag of Visual Words + χ² classifier | done | dense k=1024: bal. acc 0.667 full, 0.642 / AUC 0.770 with mask |
| a03 | HOG + LBP texture + SVM | planned | |
| a04 | Haar-cascade cat-face crop vs full image | planned | |
| [b01](b01_embeddings.md) | Frozen embeddings (ResNet-50, DINOv2, CLIP) + linear probe / kNN | done | DINOv2: bal. acc 0.953 ± 0.084, AUC 0.987 |
| b02 | Fine-tuning with augmentation | planned | |
| [b03](b03_detector_crop.md) | Mask R-CNN cat crop / mask as preprocessing for all methods | done | DINOv2 + mask: bal. acc **0.971 ± 0.035**, AUC 1.00; a01 falls to chance |
| b04 | Grad-CAM explanations | planned | |
| [b06](b06_luma_transfer.md) | DINOv2 + mask on real Luma frames; photo→Luma transfer; scene-only control | done (dev CV) | **acc 0.956 vs. Luma 0.648 on the same visits**; photos alone don't transfer (0.64) |
| [c01](c01_body_scan.md) | Photogrammetry body scan of a resting cat | done | both cats scanned (RealityCapture, OBJ + 4096² texture); face scans had failed |
| [c02](c02_fur_patches.md) | Fur-patch segmentation on the textured 3D body | done | dark / orange / white: Sunny 65/25/10 %, Nui 83/12/5 % (one pose each) |
| c03 | Render the body model from Luma-like top-down views → 2D patch templates | planned | |
| c04 | 2D fur-patch map in camera frames, matched against the templates | planned | |
| c05 (stretch) | Pose fitting: render-and-compare of the 3D model to a frame | planned | |

All numbers are on splits **personal_v2** (see e03); v1 numbers are kept only in e02/e03.

Suggested order: e02 → a01 → b01 → a02 sweep → b02 (GPUhub) → b04 → c01–c04.

## Roadmap and rationale

### A — Classic CV (OpenCV, scikit-image, scikit-learn; local CPU)
- **a01, colour histogram (HSV/Lab) + SVM.** The floor: can fur colour alone separate the cats?
- **a02, SIFT + Bag of Visual Words.** The core idea from IDEAS.md. Vocabulary via MiniBatchKMeans
  (k ∈ 64/256/1024), tf-idf, χ²-kernel SVM. Variants: keypoints vs dense SIFT, RootSIFT. Swept in W&B.
- **a03, HOG + LBP.** Fur pattern and markings as texture.
- **a04, cat-face crop with OpenCV's bundled `haarcascade_frontalcatface_extended.xml`.** Full image vs
  crop for a01–a03. Expect a lower hit rate on Luma top-down frames.
- a05 (optional): VLAD encoding, only if a02 looks promising.

### B — Deep learning (torch/timm; GPUhub for training)
- **b01, frozen embeddings + logistic regression / kNN.** Cheap, strong, and runs on CPU. The direct
  counterpart to a02.
- **b02, fine-tuning ResNet-50 / EfficientNet-B0 / ConvNeXt-T.** RandomResizedCrop, flip,
  ColorJitter, and RandomGrayscale as an IR proxy. Head first, then gradual unfreeze. Sweep lr/aug.
- **b03, detector crop (torchvision Mask R-CNN, COCO "cat").** Shared preprocessing ablation for A and B.
- **b04, Grad-CAM** on b02. Shows what separates the cats and feeds `labelling_guide.md`.
- b05 (optional): prototype / metric learning. Natural abstain score, handles "together".

### C — 3D body scan and fur-patch map (feasibility study)
What IDEAS.md found so far: a phone scan is possible (an iPhone with LiDAR and a 3D scanner app),
but a cat that is awake moves too much, and a sleeping cat covers its face. So the target moves from
the **face to the body**. The question is whether the layout of the fur patches is a stable identity
signature, and how a 3D model gets back to the 2D camera stream.

The hard part is mapping the 3D model to the 2D video. Registering a deformable cat pose per frame
is a research problem. The plan avoids it by going **3D → many 2D views once, offline** and
comparing in 2D:

- **c01, capture.** iPhone LiDAR scan (Polycam / 3D Scanner App, export a textured `.obj`/`.ply`)
  of a resting, curled-up cat. The body is larger and stiller than the face. Alternative: a slow
  video orbit → COLMAP (`pycolmap`) → mesh or Gaussian Splatting (`gsplat`) on the GPUhub. Record what
  works and how often a scan succeeds.
- **c02, fur patches in 3D.** Clean the mesh in Open3D, cluster vertex/texture colours in Lab
  (k-means, a classic CV link to track A) into fur patches, and label the patches.
- **c03, 3D → 2D templates.** Render the textured model with Open3D offscreen from many top-down
  camera poses (the Luma looks down into the drum) → synthetic images and patch masks per cat.
  These are templates, and also extra training data for A/B.
- **c04, 2D fur-patch map.** In real frames, segment the cat (b03 detector or SAM), then the patches
  (same Lab clustering). Describe the layout as patch area ratios, centroids relative to the body axis,
  and Hu moments. Match against the c03 templates of each cat. This works without any per-frame 3D fit.
- **c05 (stretch), render-and-compare.** Optimise the pose of the model so its rendered patch mask
  matches a frame (silhouette + patch IoU). This is only worth it if c04 shows that patch layouts separate
  the cats.

Meshes and renders are logged as `wandb.Object3D` / artifacts. The 2D patch descriptor from c04 can
also feed the A-track classifier as a feature.
