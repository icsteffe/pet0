"""Compute and cache a feature method's features for every photo in a splits file.

    uv run python -m sunnynui.experiments.features -c configs/b01_embedding.yaml \
        --set backbone=vit_small_patch14_dinov2.lvd142m

The runner only computes features for the images a run touches (dev folds, plus the test
split with ``--final``). This fills the cache for *all* photos, including test and
``together``. That is needed, for example, for linking same-session photos into one group
before splitting (``dataset build --link-embeddings``). Prints the cache file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sunnynui.data.dataset import SPLITS, load_splits
from sunnynui.experiments.methods import FeatureMethod, build
from sunnynui.experiments.run import load_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--splits", type=Path, default=SPLITS, help="any splits/manifest CSV")
    args = ap.parse_args(argv)

    conf = load_config(args.config, args.set)
    method = build(conf["method"], conf["params"])
    if not isinstance(method, FeatureMethod):
        ap.exit(1, f"{conf['method']} has no per-image features\n")
    paths = load_splits(args.splits)["path"].tolist()
    X = method.features(paths)
    print(f"{X.shape[0]} images x {X.shape[1]} features -> {method.cache_file().as_posix()}")


if __name__ == "__main__":
    main()
