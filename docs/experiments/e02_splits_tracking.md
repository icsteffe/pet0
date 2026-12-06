# e02 — Manifest, leak-free splits, W&B tracking, majority baseline

| | |
|---|---|
| Track | e (data / infrastructure) |
| Status | done (2026-12-03) |
| Code | `src/sunnynui/data/dataset.py`, `src/sunnynui/tracking.py`, `src/sunnynui/evaluate.py`, `src/sunnynui/experiments/` |
| Config | `configs/e02_majority.yaml` |
| Data | `data/manifests/personal_v1.csv`, frozen `data/splits/personal_v1.csv` |
| W&B | group `e02` → [majority run](https://forge.coreweave.com/wandb/janick-steffen-hslu/pet0/runs/cd4lzgzf) |
| Report | `daten.tex` (Aufteilung), `methodik.tex` |

## Goal
A shared protocol, so that every later method (A, B, C) is scored on the same folds with the same
metrics and is directly comparable, plus a floor that every method must beat.

## Setup
- **Manifest:** 277 photos from the `cat_*` folders, with sha1, size, EXIF time and a 64-bit
  difference hash. A file labelled with two classes would be dropped (there were none).
- **Grouping against leakage:** only 16 of 277 photos still have an EXIF timestamp (most were
  exported through a messenger), so time-based burst grouping alone does not work. Photos are joined
  into one group when their dHash differs in ≤ 10 of 64 bits, or when their EXIF times are ≤ 30 s apart.
  Spot check: the largest group (12 photos) is a genuine burst of Nui lying under a drying rack.
- **Splits:** a StratifiedGroupKFold draws ~20 % of the groups as the frozen **test** split, and 5 folds
  cover the rest (**dev**). `together` photos are kept separately for abstain tests later. Seed 42.
- **Metrics** (`evaluate.py`): acc, balanced acc, recall per cat, macro-F1, AUC, log-loss, ECE,
  and accuracy at 95/90/80 % coverage. Ties at the coverage cut-off count at their expected accuracy.
- **Tracking:** W&B team `janick-steffen-hslu`, project `pet0`, with group = experiment id and
  config + git commit + splits hash per run. Out-of-fold predictions go to `outputs/runs/<run>/oof.csv`.

## Results
| Split | Sunny | Nui | Photos |
|---|---|---|---|
| dev, 5 folds | 107 | 74 | 181 (36–37 per fold) |
| test (frozen) | 27 | 19 | 46 |
| together | – | – | 50 |

233 groups, 22 of them with more than one photo. No group crosses dev/test or two folds.

| Run | Acc | Bal. acc | AUC |
|---|---|---|---|
| majority | 0.591 ± 0.011 | 0.500 | 0.500 |

## Conclusion
**Superseded by e03:** the dHash/time groups miss same-session photos. Use `personal_v2`.

The floor is **59 % accuracy / 50 % balanced accuracy**, roughly the 60 % Luma figure, so the Luma's
own recognition is barely better than always guessing Sunny. Report **balanced accuracy** first,
because of the 59/41 class balance.

Gotcha: `WANDB_TEAM` in `.env` must be the *team* entity (`janick-steffen-hslu`), not the
organization (`…-org`). W&B refuses to log runs to an organization.
