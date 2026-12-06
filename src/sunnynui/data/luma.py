"""Frozen splits for the labelled Luma visits (experiment e05).

    uv run python -m sunnynui.data.luma build            # once; --force to rebuild
    uv run python -m sunnynui.data.luma show

Rows are the visits labelled ``sunny`` / ``nui`` in ``data/labels/visits.csv`` that have a
thumbnail. CLAUDE.md: the **most recent ~20 %** of visits form the frozen test set; the rest are
split into 5 folds. Visits less than ``GAP_MINUTES`` apart are one group (the same cat coming
back right away looks almost identical), and groups never cross splits or folds.

The splits file has the same columns the runner expects (``path, label, group, split, fold``)
plus ``visit_id``, ``time_utc`` and ``luma`` (the Luma's own guess, for the same-visit
comparison).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "luma_v1"
SPLITS = Path(f"data/splits/{VERSION}.csv")
INDEX = Path("data/raw/luma/visits.csv")
LABELS = Path("data/labels/visits.csv")
ROOT = Path("data/raw/luma")
TEST_SHARE = 0.2
GAP_MINUTES = 15
N_FOLDS = 5
SEED = 42


def labelled_visits(index: Path = INDEX, labels: Path = LABELS, root: Path = ROOT) -> pd.DataFrame:
    v = pd.read_csv(index, dtype={"visit_id": str})
    lab = pd.read_csv(labels, dtype={"visit_id": str})
    d = v.merge(lab[["visit_id", "cat"]], on="visit_id")
    d = d[d["cat"].isin(["sunny", "nui"]) & d["thumbnail"].fillna("").str.endswith(".jpg")]
    d = d.assign(
        path=[str(root / t).replace("\\", "/") for t in d["thumbnail"]],
        label=d["cat"],
        luma=d["luma_label"].str.lower(),
    )
    return d.sort_values("time_utc").reset_index(drop=True)


def time_groups(times: pd.Series, gap_minutes: int = GAP_MINUTES) -> np.ndarray:
    """Consecutive visits closer than ``gap_minutes`` share a group (times must be sorted)."""
    t = pd.to_datetime(times, format="ISO8601", utc=True)
    new = t.diff().dt.total_seconds().fillna(np.inf) > gap_minutes * 60
    return np.cumsum(new.to_numpy()) - 1


def make_splits(
    d: pd.DataFrame, test_share: float = TEST_SHARE, n_folds: int = N_FOLDS, seed: int = SEED
) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold

    out = d.sort_values("time_utc").reset_index(drop=True).copy()
    out["group"] = time_groups(out["time_utc"])
    # test = the most recent groups covering ~test_share of the visits (time-ordered, frozen)
    n_test = int(round(test_share * len(out)))
    first_test_group = out["group"].iloc[len(out) - n_test]
    out["split"] = np.where(out["group"] >= first_test_group, "test", "dev")
    out["fold"] = -1
    dev = out[out["split"] == "dev"]
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val) in enumerate(cv.split(dev, dev["label"], dev["group"])):
        out.loc[dev.index[val], "fold"] = fold
    cols = ["path", "label", "group", "split", "fold", "visit_id", "time_utc", "luma"]
    return out[cols]


def summary(s: pd.DataFrame) -> str:
    lines = [pd.crosstab(s["split"], s["label"], margins=True).to_string()]
    dev = s[s["split"] == "dev"]
    lines.append("dev folds:\n" + pd.crosstab(dev["fold"], dev["label"]).to_string())
    test = s[s["split"] == "test"]
    lines.append(f"test: {test['time_utc'].min()[:10]} .. {test['time_utc'].max()[:10]}")
    lines.append(
        f"groups: {s['group'].nunique()} ({(s.groupby('group').size() > 1).sum()} with >1 visit)"
    )
    for name, part in [("dev", dev), ("test", test)]:
        lines.append(
            f"Luma on {name}: acc {(part['luma'] == part['label']).mean():.3f} (n={len(part)})"
        )
    return "\n\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true", help="overwrite the frozen splits")
    sub.add_parser("show")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        if SPLITS.exists() and not args.force:
            ap.exit(1, f"{SPLITS} exists (frozen). Use --force only if you mean to re-split.\n")
        s = make_splits(labelled_visits())
        SPLITS.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(SPLITS, index=False)
        print(f"-> {SPLITS}")
    else:
        s = pd.read_csv(SPLITS, dtype={"visit_id": str})
    print(summary(s))


if __name__ == "__main__":
    main()
