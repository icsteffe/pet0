# e05 — Frozen splits for the Luma visits

| | |
|---|---|
| Track | e (data) |
| Status | done (frozen 2026-12-06) |
| Code | `src/sunnynui/data/luma.py` (`build` / `show`) |
| Data | `data/splits/luma_v1.csv` (gitignored), from e04 labels |
| Report | `daten.tex`, "Luma-Bilder"; `vergleich.tex` |

## Goal
An evaluation set on real Luma frames, as CLAUDE.md requires (gate 2): the frozen test set is the most
recent ~20 % of labelled visits, never used for training or model selection.

## Setup
- Rows: the 171 visits labelled Sunny or Nui (the 3 "unknown" visits are left out).
- **Groups:** visits less than 15 minutes apart form one group, because the same cat coming back
  right away looks almost identical. 142 groups; 22 of them hold more than one visit.
- **Test:** the most recent groups that cover 20 % of the visits, frozen. **Dev:** the rest, in 5
  `StratifiedGroupKFold` folds (seed 42).
- Each row keeps the Luma's own guess (`luma`), so every method is compared with the Luma on the
  *same* visits. The runner logs `fold/luma_acc` and the related metrics automatically.

## Results
| Split | Sunny | Nui | Visits | Period | Luma accuracy |
|---|---|---|---|---|---|
| Dev (5 folds) | 81 | 56 | 137 | 2026-11-05 – 11-29 | 0.650 |
| **Test (frozen)** | 22 | 12 | **34** | 2026-11-30 – 12-06 | 0.500 |

The folds are balanced (27–28 visits, 11–12 Nui each).

## Conclusion
- The test set is small (34 visits, one week). One wrong visit moves the accuracy by 3 points.
  Report it with a confidence interval, and grow it with later syncs (a new frozen version
  `luma_v2`, never by editing v1).
- The Luma was especially weak in the test week (50 %), so the test set is a hard benchmark for it,
  not an easy one for us.
