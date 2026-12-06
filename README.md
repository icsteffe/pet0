# Sunny & Nui Distinguisher

Personal computer-vision project: tell the look-alike cats **Sunny** and **Nui** apart on
Petlibro Luma litter-box images. See [CLAUDE.md](CLAUDE.md) for goals, hard rules and the phased plan.

## Setup

```bash
uv sync --group train --group dl
cp .env.example .env            # Petlibro sub-account, W&B (team entity!), gpuhub_token
cp .userenv.template .userenv   # where heavy jobs run (GPUhub by default)
uv run pytest
```

## Experiments

Roadmap and results: [docs/experiments/README.md](docs/experiments/README.md). Each run is logged
to W&B and scored on the same leak-free folds:

```bash
uv run python -m sunnynui.data.dataset build                       # once: manifest + frozen splits
uv run python -m sunnynui.experiments.run -c configs/a01_color_hist.yaml
uv run python -m sunnynui.experiments.run -c configs/a01_color_hist.yaml --set space=lab
WANDB_MODE=offline uv run python -m sunnynui.experiments.run -c ...   # without network
```

GPU jobs go to the HSLU GPUhub: [scripts/README.md](scripts/README.md).

## Report and slides (German, HSLU look)

```bash
uv run python -m sunnynui.figures    # rebuild all charts -> docs/report/img/fig_*.pdf (+ .png)
latexmk -cd docs/report/report.tex   # -> docs/build/report.pdf
latexmk -cd docs/slides/slides.tex   # -> docs/build/slides.pdf
```

## Label personal photos (e01)

1. Import downloaded photos into `data/raw/personal/my_pets/` (`data/` is gitignored).
   HEIC is converted to JPEG (browsers can't show HEIC), other images are copied, videos skipped:
   ```bash
   uv run python -m sunnynui.data.import_photos ~/Downloads/pets
   ```
2. Start the labeller:
   ```bash
   uv run python -m sunnynui.data.label_photos
   ```
3. In the browser: **S** = Sunny, **N** = Nui, **T** = both together, **U** = clear,
   **←/→** navigate, **Space** = jump to next unlabelled.

Labelled photos are *copied* to `data/raw/personal/cat_sunny/`, `cat_nui/` and `cat_together/`;
originals stay untouched. Restarting resumes at the first unlabelled photo.
Use `--src` / `--out` to point at other folders.

## Fetch and label Luma visits (e04)

Needs `PETLIBRO_EMAIL`, `PETLIBRO_PASSWORD` and `PETLIBRO_REGION` in `.env`. The sync only *reads*
from the Petlibro cloud; it never sends commands to the litter box.

1. Fetch new visits (thumbnail + the Luma's own guess) into `data/raw/luma/`:
   ```bash
   uv run python -m sunnynui.data.sync
   ```
   Without arguments it continues from the newest visit it already has; `--since 7d` sets a fixed
   window. **Run it at least every ~4 weeks**: the cloud deletes visit pictures about 30 days after
   the visit, and visits whose picture is gone are marked `expired` and skipped.
2. Label them:
   ```bash
   uv run python -m sunnynui.data.label_visits
   ```
   In the browser: **S** = Sunny, **N** = Nui, **X** = unknown (both cats, no cat, cat not
   recognisable), **U** = clear, **L** = show/hide the Luma's guess (hidden by default so it
   doesn't bias you), **←/→** navigate, **Space** = next unlabelled.

Labels are saved immediately to `data/labels/visits.csv` (`visit_id, cat, labelled_by, date`).
Restarting resumes at the first unlabelled visit; newly synced visits simply show up as unlabelled.
