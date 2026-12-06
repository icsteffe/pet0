# e04 — Luma visits: fetch and label

| | |
|---|---|
| Track | e (data) |
| Status | done (labelled 2026-12-06; new visits can be synced and labelled at any time) |
| Code | `src/sunnynui/petlibro/` (client, models), `src/sunnynui/data/sync.py`, `src/sunnynui/data/label_visits.py` |
| Data | `data/raw/luma/visits.csv` + `<visit_id>/thumbnail.jpg`; labels `data/labels/visits.csv` (gitignored) |
| API | details in `docs/api_findings.md` |
| Report | `daten.tex`, "Luma-Bilder" |

## Goal
Real Luma frames with ground-truth labels: the data for the frozen Luma test set (gate 2) and for
measuring the Luma's own accuracy (about 60 % according to the brief).

## Setup
- **Read-only sync** from the Petlibro cloud (`/device/workRecord/list`, one request per day, ≥ 2 s
  apart). Per visit it stores one 1920×1080 thumbnail (taken from above as the cat enters) and the
  Luma's guess (`luma_label`, untrusted).
- The cloud deletes pictures **about 30 days** after a visit, while the records stay for about 100
  days. The backfill on 2026-12-06 found 393 visits since 2026-08-26, but only 174 still had a picture.
- **Labelling** follows the e01 procedure: a local web UI with keys S / N / X (unknown) / U. Labels
  are stored per visit in `data/labels/visits.csv`. The Luma's guess is hidden by default (L shows
  it), to avoid anchoring.

## Results
| | Visits |
|---|---|
| Records since 2026-08-26 | 393 (Luma: Nui 207, Sunny 178, unknown 8) |
| With picture (since 2026-11-05) | 174 |
| **Labelled** (by the owner) | **174: Sunny 103, Nui 68, unknown 3** |

**The Luma's own recognition against these labels** (171 clear visits):

| Labelled \ Luma says | Nui | Sunny |
|---|---|---|
| Nui (68) | 54 | 14 |
| Sunny (103) | **51** | 52 |

- **Accuracy 0.620**, balanced accuracy 0.649. This confirms the "about 60 %" from the brief.
- Strongly biased towards Nui. Recall: Nui 0.79, but **Sunny only 0.50**: half of Sunny's visits are
  booked as Nui. The Luma never abstained on these visits ("Unknown pet" appeared only on 8 older
  visits without a picture).
- By time of day (Europe/Zurich):
  - Day (7–22 h, n = 138): accuracy 0.63, Sunny recall 0.46, Nui 0.84.
  - Night (22–7 h, n = 33): accuracy 0.58, Sunny 0.63, Nui 0.33.
  - The night sample is small. The bias flips at night.
- By week the accuracy varies between 0.45 and 0.80 (22–40 visits per week), with no clear trend.
- **No IR / grayscale frames:** even the least colourful night frames are in colour (the box lights
  up the cat). The camera always sees head, shoulders and back from above.
- Only 3 of 174 frames (1.7 %) are unusable.

## Conclusion
- The target is real: the Luma misattributes **38 %** of visits, mostly Sunny → Nui. The baseline
  to beat on the same visits is 0.620 accuracy (0.649 balanced).
- The owner tells the cats apart by the **shoulder pattern**: Sunny has more orange and asymmetric
  patches, Nui is darker and more even. This matches c02 (Sunny 25 % vs Nui 12 % orange) and the
  camera view, which shows exactly the shoulders. Details in
  [labelling_guide.md](../labelling_guide.md).
- Pictures are only kept about 30 days. Keep syncing (README) to grow the Luma set.
- Next: build the Luma manifest and splits (test = the most recent ~20 % of visits, frozen), then run
  DINOv2 + mask (b03, the best dev method) on Luma frames and compare with the Luma's 0.62 on the
  same test visits.
