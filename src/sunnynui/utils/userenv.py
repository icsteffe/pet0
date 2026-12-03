"""Per-user settings: where model work runs and on which device.

The settings live in ``.userenv`` at the repo root, one ``KEY=VALUE`` per line; copy
``.userenv.template`` to start. The file is not in git, since every machine differs.
An environment variable of the same name overrides the file, and a missing key
falls back to the default in ``DEFAULTS``.

The code runs in one of three places, each with its own device setting:

- ``gpuhub``: a job or notebook on GPUHub, ``PETS_DEVICE_GPUHUB``;
- ``docker``: the container of the ``Dockerfile``, ``PETS_DEVICE_DOCKER``;
- ``local``: anything else, such as the laptop, ``PETS_DEVICE_LOCAL``.

``PETS_DEVICE`` in the environment overrides all three, for one command.

Ported from SAC0. No torch at module level: tests and the service import this
module without the model packages; ``device()`` imports torch when called.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FILE = REPO / ".userenv"

DEFAULTS = {
    # Where model-heavy work runs: gpuhub or local.
    "PETS_COMPUTE": "gpuhub",
    # Device per place: auto, cuda, mps or cpu.
    "PETS_DEVICE_LOCAL": "auto",
    "PETS_DEVICE_GPUHUB": "cuda",
    "PETS_DEVICE_DOCKER": "cpu",
    # Docker: where the image is built and run, its name, its torch build, the port.
    "PETS_DOCKER_HOST": "local",
    "PETS_DOCKER_IMAGE": "sunnynui:latest",
    "PETS_DOCKER_TORCH": "cpu",
    "PETS_DOCKER_PORT": "8000",
}
CHOICES = {
    "PETS_COMPUTE": ("gpuhub", "local"),
    "PETS_DEVICE_LOCAL": ("auto", "cuda", "mps", "cpu"),
    "PETS_DEVICE_GPUHUB": ("auto", "cuda", "mps", "cpu"),
    "PETS_DEVICE_DOCKER": ("auto", "cuda", "mps", "cpu"),
    "PETS_DOCKER_TORCH": ("cpu", "cuda"),
}
PLACES = ("local", "gpuhub", "docker")


def parse(text):
    """``KEY=VALUE`` lines into a dict; blank lines and ``#`` comments skipped."""
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def load(path=FILE):
    """The settings of the file, an empty dict without one."""
    try:
        return parse(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return {}


def get(key, path=FILE, environ=None):
    """A setting: the environment first, then the file, then the default.

    Raises:
        ValueError: The value is not one the key allows.
    """
    environ = os.environ if environ is None else environ
    value = environ.get(key) or load(path).get(key) or DEFAULTS.get(key)
    allowed = CHOICES.get(key)
    if allowed and value not in allowed:
        source = "environment" if environ.get(key) else Path(path).name
        raise ValueError(f"{key}={value} in the {source} is not one of {', '.join(allowed)}")
    return value


def place(environ=None):
    """Where the code runs: gpuhub, docker or local.

    The GPUHub runner and the Dockerfile set ``PETS_PLACE``. A notebook kernel on
    GPUHub does not go through the runner, so its home directory gives it away.
    """
    environ = os.environ if environ is None else environ
    if environ.get("PETS_PLACE") in PLACES:
        return environ["PETS_PLACE"]
    if Path("/.dockerenv").exists():
        return "docker"
    if Path("/home/jovyan").is_dir():
        return "gpuhub"
    return "local"


def default_device(choices, fallback, path=FILE, environ=None):
    """A ``--device`` default: the device set for this place if the script takes it.

    For scripts that name their device explicitly; ``auto`` and devices outside
    ``choices`` keep the script's own default.
    """
    wanted = device_setting(path, environ)
    return wanted if wanted in choices else fallback


def device_setting(path=FILE, environ=None):
    """The device asked for here: ``PETS_DEVICE``, else the one for this place."""
    environ = os.environ if environ is None else environ
    if environ.get("PETS_DEVICE"):
        value = environ["PETS_DEVICE"]
        if value not in CHOICES["PETS_DEVICE_LOCAL"]:
            raise ValueError(f"PETS_DEVICE={value} is not one of auto, cuda, mps, cpu")
        return value
    return get(f"PETS_DEVICE_{place(environ).upper()}", path, environ)


def device(path=FILE, environ=None):
    """The torch device to load models on, honouring ``.userenv`` and ``PETS_DEVICE``.

    ``auto`` picks cuda, then mps, then cpu. A device that was asked for explicitly
    but is not there is an error, not a silent fall back to the CPU.
    """
    import torch

    wanted = device_setting(path, environ)
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available(),
        "cpu": True,
    }
    if wanted == "auto":
        return torch.device(next(d for d in ("cuda", "mps", "cpu") if available[d]))
    if not available[wanted]:
        raise RuntimeError(f"device {wanted} asked for in {place(environ)}, but not available")
    return torch.device(wanted)
