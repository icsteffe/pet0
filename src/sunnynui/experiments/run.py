"""Run one experiment config: 5-fold CV on the dev split, logged to W&B.

    uv run python -m sunnynui.experiments.run -c configs/a01_color_hist.yaml
    uv run python -m sunnynui.experiments.run -c configs/a01_color_hist.yaml --set C=10
    uv run python -m sunnynui.experiments.run -c configs/a01_color_hist.yaml --final
    WANDB_MODE=offline uv run python -m sunnynui.experiments.run -c ...

A config is YAML::

    id: a01                  # experiment id = W&B group, docs/experiments/a01_*.md
    method: color_hist       # key in experiments/methods.py
    params: {space: hsv, bins: [8, 4, 4], C: 1.0}
    data: {splits: data/splits/personal_v1.csv}   # optional, this is the default
    notes: free text shown in W&B

Each fold logs ``fold/<metric>``; the run summary gets ``cv/<metric>_mean`` and
``_std`` plus metrics over the pooled out-of-fold predictions (``oof/<metric>``).
The out-of-fold predictions are written to ``outputs/runs/<run name>/oof.csv``.

The frozen test split is touched **only** with ``--final``: fit on all dev data,
score the test split once, log ``test/<metric>``. Use it once per method, at the end.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sunnynui import evaluate, tracking
from sunnynui.data.dataset import SPLITS, load_splits
from sunnynui.experiments.methods import build


def parse_value(text: str):
    """``--set`` values as YAML, so ``10``, ``0.5``, ``[8,4,4]`` and ``lab`` all work."""
    return yaml.safe_load(text)


def load_config(path: Path, overrides: list[str] = ()) -> dict:
    conf = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("id", "method"):
        if key not in conf:
            raise ValueError(f"{path}: missing '{key}'")
    conf.setdefault("params", {})
    conf.setdefault("data", {})
    for item in overrides:
        key, _, value = item.partition("=")
        conf["params"][key] = parse_value(value)
    return conf


def name_for(conf: dict) -> str:
    params = [
        (k, "x".join(map(str, v)) if isinstance(v, list) else v)
        for k, v in sorted(conf["params"].items())
        if isinstance(v, (int, float, str, bool, list))
    ]
    return tracking.run_name(conf["id"], conf["method"].replace("_", "-"), params=params)


def cross_validate(conf: dict, splits: pd.DataFrame, log=print) -> tuple[list[dict], pd.DataFrame]:
    """Per-fold metrics and the out-of-fold predictions of the dev split."""
    dev = splits[splits["split"] == "dev"]
    per_fold, oof = [], []
    for fold in sorted(dev["fold"].unique()):
        train, val = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        t0 = time.perf_counter()
        model = build(conf["method"], conf["params"]).fit(train["path"].tolist(), train["label"])
        p = model.predict_proba(val["path"].tolist())
        m = evaluate.compute(val["label"], p)
        m["seconds"] = time.perf_counter() - t0
        per_fold.append(m)
        log(fold, m)
        oof.append(val.assign(p_sunny=p))
    return per_fold, pd.concat(oof)


def final_test(conf: dict, splits: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    dev, test = splits[splits["split"] == "dev"], splits[splits["split"] == "test"]
    model = build(conf["method"], conf["params"]).fit(dev["path"].tolist(), dev["label"])
    p = model.predict_proba(test["path"].tolist())
    return evaluate.compute(test["label"], p), test.assign(p_sunny=p)


def log_curves(run, prefix: str, preds: pd.DataFrame) -> None:
    """Confusion matrix and the coverage-accuracy curve as W&B charts."""
    import wandb

    y = evaluate.to_binary(preds["label"])
    p = preds["p_sunny"].to_numpy()
    run.log(
        {
            f"{prefix}/confusion": wandb.plot.confusion_matrix(
                y_true=y.tolist(),
                preds=(p >= 0.5).astype(int).tolist(),
                class_names=["nui", "sunny"],
            )
        }
    )
    cov = np.linspace(0.5, 1.0, 11)
    table = wandb.Table(
        data=[[c, evaluate.coverage_accuracy(y, p, c)] for c in cov],
        columns=["coverage", "accuracy"],
    )
    run.log({f"{prefix}/coverage_accuracy": wandb.plot.line(table, "coverage", "accuracy")})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a param, e.g. --set C=10 (repeatable)",
    )
    ap.add_argument("--final", action="store_true", help="also score the frozen test split once")
    ap.add_argument(
        "--mode",
        choices=["online", "offline", "disabled"],
        default=None,
        help="W&B mode (default: WANDB_MODE or online)",
    )
    args = ap.parse_args(argv)

    conf = load_config(args.config, args.set)
    splits_file = Path(conf["data"].get("splits", SPLITS))
    splits = load_splits(splits_file)
    name = name_for(conf)
    run = tracking.init(
        conf["id"],
        {
            **conf,
            "config_file": args.config.as_posix(),
            "splits_hash": tracking.file_hash(splits_file),
            "final": args.final,
        },
        name=name,
        tags=[conf["method"], *(["final"] if args.final else [])],
        mode=args.mode,
    )
    if conf.get("notes"):
        run.notes = conf["notes"]

    def log_fold(fold, m):
        run.log({"fold": int(fold), **{f"fold/{k}": v for k, v in m.items()}})
        print(f"fold {fold}: acc {m['acc']:.3f}  bal_acc {m['bal_acc']:.3f}  auc {m['auc']:.3f}")

    per_fold, oof = cross_validate(conf, splits, log_fold)
    agg = evaluate.aggregate(per_fold)
    pooled = evaluate.compute(oof["label"], oof["p_sunny"])
    run.summary.update({f"cv/{k}": v for k, v in agg.items()})
    run.summary.update({f"oof/{k}": v for k, v in pooled.items()})
    log_curves(run, "oof", oof)

    out = tracking.OUTPUTS / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    oof[["path", "label", "group", "fold", "p_sunny"]].to_csv(out / "oof.csv", index=False)
    print(
        f"\n{name}\ncv  acc {agg['acc_mean']:.3f} +/- {agg['acc_std']:.3f}   "
        f"bal_acc {agg['bal_acc_mean']:.3f} +/- {agg['bal_acc_std']:.3f}   "
        f"auc {agg['auc_mean']:.3f}   acc@90%cov {agg['acc_at_cov90_mean']:.3f}"
    )

    if args.final:
        test_m, test_pred = final_test(conf, splits)
        run.summary.update({f"test/{k}": v for k, v in test_m.items()})
        log_curves(run, "test", test_pred)
        test_pred[["path", "label", "p_sunny"]].to_csv(out / "test.csv", index=False)
        print(
            f"test acc {test_m['acc']:.3f}  bal_acc {test_m['bal_acc']:.3f}"
            f"  auc {test_m['auc']:.3f}"
        )
    if run.url:
        print(f"W&B: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
