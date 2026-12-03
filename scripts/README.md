# GPUhub runner (`scripts/gpuhub.py`, `scripts/compute.py`)

Ported from the SAC0 project (see `../SAC0/code/scripts/README.md` for the full background).
Develop locally, and run GPU-heavy work (b02 fine-tuning, c02 reconstruction) on the HSLU GPUhub
(`https://gpuhub.labservices.ch`, NVIDIA A16) over the JupyterHub API. There is no SSH, and nothing
needs installing on the server.

```
local ──sync──▶ ~/pets0/code on GPUhub ──run──▶ detached job on the A16
      ◀──logs── ~/pets0/jobs/<job>/log
      ◀──pull── outputs/runs, checkpoints
```

## Setup (once)
1. Create a token at `https://gpuhub.labservices.ch/hub/token` and add it to `.env` as
   `gpuhub_token=...`. Start your server (GPU profile) in the browser.
2. `cp .userenv.template .userenv` (option 1, GPUhub, is the default).
3. From the repo root:
   ```bash
   uv run python -m scripts.gpuhub status                  # user, server, GPU
   uv run python -m scripts.gpuhub sync --env              # code + .env (without gpuhub_* lines)
   uv run python -m scripts.gpuhub run "pip install --user uv && uv sync --group train --group dl"
   uv run python -m scripts.gpuhub push data/raw/personal  # private photos -> your GPUhub home only
   uv run python -m scripts.gpuhub push data/splits
   ```
   `GPUHUB_REMOTE=<name>` uses a different folder than `~/pets0` on the server, for a second workspace.

## Day to day
```bash
uv run python -m scripts.compute -- uv run python -m sunnynui.experiments.run -c configs/b02_finetune.yaml
uv run python -m scripts.gpuhub jobs
uv run python -m scripts.gpuhub logs <job> -f
uv run python -m scripts.gpuhub pull outputs/runs
```
`compute` runs wherever `PETS_COMPUTE` in `.userenv` says (`--local` / `--gpuhub` override it once).
On GPUhub it syncs the code, starts the job detached and follows its log. Ctrl-C stops following,
not the job. Jobs get `PETS_PLACE=gpuhub`, so `userenv.device()` picks `PETS_DEVICE_GPUHUB` (cuda).
W&B runs log straight from the server (the key comes from the synced `.env`).

Servers live at most 24 hours, and detached jobs stop with them. `gpuhub_watch.py` (SAC0's resume
controller) was not ported, because runs here are short.

## Windows notes
Two of the ported tests are skipped on Windows: one needs symlink privileges, the other uses WSL bash.
