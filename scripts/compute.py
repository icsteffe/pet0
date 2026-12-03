r"""Run a model job where ``.userenv`` says: on GPUHub or on this machine.

    python -m scripts.compute -- uv run python -m sunnynui.experiments.run --config configs/b02.yaml
    python -m scripts.compute --pull outputs/runs -- uv run python -m ...

With ``PETS_COMPUTE=gpuhub`` the command goes to GPUHub through ``scripts.gpuhub
run``: the code is synced, the job runs on the A16 and its log is followed here.
``--pull`` then downloads the paths the job wrote. With ``PETS_COMPUTE=local`` the
command runs here, and ``--pull`` has nothing to do.

``--local`` and ``--gpuhub`` override the setting for one call.
"""

import argparse
import subprocess
import sys

from sunnynui.utils import userenv


def plan(command, compute, pulls=()):
    """The commands to run, in order, for a job and where it should run."""
    if compute == "local":
        return [list(command)]
    gpuhub = [sys.executable, "-m", "scripts.gpuhub"]
    return [[*gpuhub, "run", "--", *command]] + [[*gpuhub, "pull", p] for p in pulls]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--local", action="store_true", help="run here this time")
    where.add_argument("--gpuhub", action="store_true", help="run on GPUHub")
    ap.add_argument("--pull", action="append", default=[], help="path to download after a job")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("give the command to run after --")
    compute = "local" if args.local else "gpuhub" if args.gpuhub else userenv.get("PETS_COMPUTE")
    print(f"[compute] running on {compute}: {' '.join(command)}", flush=True)
    for step in plan(command, compute, args.pull):
        code = subprocess.call(step)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
