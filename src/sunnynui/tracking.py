"""Weights & Biases runs for the experiments (ported from SAC0's ``tracking.py``).

Settings come from the ``.env`` at the repo root, under this project's names:

=================  ==========================  =====================================
``.env`` key       W&B setting                 note
=================  ==========================  =====================================
``WANDB_API``      ``WANDB_API_KEY``           never printed or logged
``WANDB_TEAM``     entity                      the team slug in wandb.ai/TEAM/PROJECT
``WANDB_PROJECT``  project
``WANDB_NAME``     (not exported)              W&B reads ``WANDB_NAME`` as the *run*
                                               name, which would name every run alike
=================  ==========================  =====================================

An exported ``WANDB_API_KEY`` / ``WANDB_ENTITY`` / ``WANDB_PROJECT`` takes precedence.
``WANDB_MODE=offline`` or ``disabled`` works as usual (tests use ``disabled``).

Conventions: ``group`` is the experiment id (``a02``), ``job_type`` the track
(``a``), and run names list the method and abbreviated parameters, for example
``a02-sift-bovw-k256-C1.00``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"


def fmt(value: Any) -> str:
    """Format one hyperparameter value for a run name."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.01:
            return f"{value:.2e}"
        return f"{value:.2f}"
    return str(value)


def run_name(*labels: Any, params: tuple[tuple[str, Any], ...] | list = ()) -> str:
    """Join plain labels and (abbreviation, value) pairs into a run name."""
    parts = [str(label) for label in labels if label]
    parts += [f"{abbr}{fmt(value)}" for abbr, value in params]
    return "-".join(parts)


def settings(env_file: Path = REPO / ".env", environ: dict | None = None) -> dict[str, str | None]:
    """Key, entity and project, from the environment first, then ``.env``."""
    from dotenv import dotenv_values

    environ = os.environ if environ is None else environ
    file = dotenv_values(env_file) if Path(env_file).exists() else {}
    return {
        "api_key": environ.get("WANDB_API_KEY") or file.get("WANDB_API"),
        "entity": environ.get("WANDB_ENTITY") or file.get("WANDB_TEAM"),
        "project": environ.get("WANDB_PROJECT") or file.get("WANDB_PROJECT") or "sunnynui",
    }


def git_state() -> dict[str, Any]:
    """Short HEAD and whether tracked files have uncommitted changes.

    On GPUHub there is no ``.git``; the runner leaves the synced commit in ``.sync-commit``.
    """
    synced = REPO / ".sync-commit"
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        head, dirty = "", ""
    if not head and synced.exists():
        return {"commit": synced.read_text().strip(), "dirty": None}
    return {"commit": head or "unknown", "dirty": bool(dirty)}


def file_hash(path: Path) -> str:
    """Short sha1 of a file, to pin the manifest or split a run used."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def init(
    exp_id: str,
    config: dict,
    name: str,
    tags: tuple[str, ...] | list[str] = (),
    mode: str | None = None,
    env_file: Path = REPO / ".env",
):
    """Start a W&B run for experiment ``exp_id`` (group) of track ``exp_id[0]``."""
    import wandb

    if not hasattr(wandb, "init"):
        # A stray ./wandb run folder shadows the package as an empty namespace package.
        raise ImportError("wandb is not installed, or a folder named wandb shadows it")
    conf = settings(env_file)
    if conf["api_key"] and not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = conf["api_key"]
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    from sunnynui.utils import userenv

    full_config = {**config, "git": git_state(), "place": userenv.place()}
    return wandb.init(
        entity=conf["entity"],
        project=conf["project"],
        group=exp_id,
        job_type=exp_id[0],
        name=name,
        config=full_config,
        tags=[exp_id, *tags],
        mode=mode,
        dir=str(OUTPUTS),
    )
