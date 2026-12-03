# e01 — Labelling personal photos

| | |
|---|---|
| Track | e (data) |
| Status | done (2026-11-26) |
| Code | `src/sunnynui/data/import_photos.py`, `src/sunnynui/data/label_photos.py` |
| Report | `daten.tex`, "Persönliche Fotos" |

## Goal
Get a first labelled set of Sunny and Nui photos to start experiments before Luma frames are
available (phase 0, API, is still open).

## Setup
- Phone photos are imported into `data/raw/personal/my_pets/`. HEIC is converted to JPEG with the
  EXIF rotation applied, and videos are skipped.
- A local web labeller (127.0.0.1 only): **S** Sunny, **N** Nui, **T** both, **U** clear.
  Photos are *copied* into `cat_sunny/`, `cat_nui/` and `cat_together/`, and the originals stay untouched.

## Results
| Class | Photos |
|---|---|
| Sunny | 134 |
| Nui | 93 |
| Together | 50 |

Resolutions vary widely, from 768×783 up to 3840×2160.

## Conclusion
This is enough for a 5-fold dev benchmark, but slightly imbalanced (59 % Sunny), so report balanced
accuracy. All the photos are phone photos in colour. The Luma's top-down and IR-night frames look
different, so results here will be optimistic. Next: e02 (manifest, leak-free splits, tracking).
