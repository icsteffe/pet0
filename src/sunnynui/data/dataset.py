"""Manifest and leak-free splits of the labelled personal photos (experiment e02).

    uv run python -m sunnynui.data.dataset build            # manifest + frozen splits
    uv run python -m sunnynui.data.dataset build --force    # rebuild splits (new version!)

The manifest ``data/manifests/personal_v1.csv`` lists every photo in the class folders
``cat_sunny``, ``cat_nui`` and ``cat_together`` with its sha1, size, EXIF time and a
perceptual hash. The splits file ``data/splits/personal_v1.csv`` adds ``group``, ``split``
(``dev``, ``test`` or ``together``) and ``fold`` (0-4 for dev, -1 otherwise).

**Groups stop leakage.** Near-identical photos (bursts, edits, re-exports) in training and
test would measure memorisation. Most photos lost their EXIF time on export, so photos are
grouped when their difference hash differs in at most ``DHASH_MAX_BITS`` of 64 bits, or when
both have EXIF times less than ``BURST_SECONDS`` apart. Splits never cut through a group -
the personal-photo version of "split by visit" in CLAUDE.md.

The test split (~20 %) is frozen: ``build`` refuses to overwrite the splits file unless
``--force`` is given, and a rebuilt split must get a new version name.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CLASS_DIRS = {"cat_sunny": "sunny", "cat_nui": "nui", "cat_together": "together"}
BINARY = ("sunny", "nui")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DHASH_MAX_BITS = 10
BURST_SECONDS = 30
N_FOLDS = 5
SEED = 42
VERSION = "personal_v1"
ROOT = Path("data/raw/personal")
MANIFEST = Path(f"data/manifests/{VERSION}.csv")
SPLITS = Path(f"data/splits/{VERSION}.csv")


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing, recompression and small edits."""
    small = np.asarray(ImageOps.grayscale(img).resize((size + 1, size), Image.LANCZOS), float)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def exif_time(img: Image.Image) -> datetime | None:
    exif = img.getexif()
    raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, DateTime
    try:
        return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S") if raw else None
    except ValueError:
        return None


def scan(root: Path = ROOT) -> pd.DataFrame:
    """One row per image in the class folders; duplicates by content are dropped."""
    rows = []
    for folder, label in CLASS_DIRS.items():
        for path in sorted((root / folder).glob("*")):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            with Image.open(path) as img:
                taken = exif_time(img)
                img = ImageOps.exif_transpose(img)
                rows.append(
                    {
                        "path": path.as_posix(),
                        "label": label,
                        "sha1": hashlib.sha1(path.read_bytes()).hexdigest(),
                        "width": img.width,
                        "height": img.height,
                        "taken_at": taken.isoformat() if taken else "",
                        "dhash": f"{dhash(img):016x}",
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # The same file under two labels is a labelling conflict: drop it everywhere.
    conflicts = df.groupby("sha1")["label"].nunique()
    bad = set(conflicts[conflicts > 1].index)
    if bad:
        print(f"dropping {len(bad)} photos labelled with two classes")
    df = df[~df["sha1"].isin(bad)].drop_duplicates("sha1").reset_index(drop=True)
    return df


@dataclass
class _UnionFind:
    parent: list[int]

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def assign_groups(
    df: pd.DataFrame, max_bits: int = DHASH_MAX_BITS, burst_seconds: int = BURST_SECONDS
) -> np.ndarray:
    """Group id per row: connected components of 'near-duplicate or same burst'."""
    n = len(df)
    uf = _UnionFind(list(range(n)))
    hashes = np.array([int(h, 16) for h in df["dhash"]], dtype=np.uint64)
    for i in range(n):
        xor = np.bitwise_xor(hashes[i], hashes[i + 1 :])
        dist = np.array([bin(int(x)).count("1") for x in xor], dtype=int)
        for j in np.nonzero(dist <= max_bits)[0]:
            uf.union(i, i + 1 + int(j))
    times = pd.to_datetime(df["taken_at"].replace("", None), errors="coerce")
    timed = times.dropna().sort_values()
    idx, vals = list(timed.index), list(timed)
    for k in range(1, len(idx)):
        if (vals[k] - vals[k - 1]).total_seconds() <= burst_seconds:
            uf.union(idx[k - 1], idx[k])
    roots = [uf.find(i) for i in range(n)]
    _, ids = np.unique(roots, return_inverse=True)
    return ids


def make_splits(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Add ``group``, ``split`` and ``fold``: ~1/n_folds test, the rest in n_folds folds."""
    from sklearn.model_selection import StratifiedGroupKFold

    out = df.copy()
    out["group"] = assign_groups(out)
    out["split"] = "together"
    out["fold"] = -1
    binary = out[out["label"].isin(BINARY)]
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(outer.split(binary, binary["label"], binary["group"]))
    out.loc[binary.index[test_idx], "split"] = "test"
    dev = binary.iloc[dev_idx]
    out.loc[dev.index, "split"] = "dev"
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val) in enumerate(inner.split(dev, dev["label"], dev["group"])):
        out.loc[dev.index[val], "fold"] = fold
    return out


def load_splits(path: Path = SPLITS) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing: run python -m sunnynui.data.dataset build")
    return pd.read_csv(path, keep_default_na=False)


def summary(splits: pd.DataFrame) -> str:
    table = pd.crosstab(
        splits["split"] + splits["fold"].map(lambda f: f" f{f}" if f >= 0 else ""),
        splits["label"],
        margins=True,
    )
    s = leak_report(splits)
    sizes = splits.groupby("group").size()
    return (
        f"{table}\n\n{len(sizes)} groups, {int((sizes > 1).sum())} with more than one photo, "
        f"largest {sizes.max()}\n"
        f"groups across dev/test: {s['dev_test']}, across folds: {s['folds']}, "
        f"mixing 'together' with single-cat photos: {s['together']}"
    )


def leak_report(splits: pd.DataFrame) -> dict[str, int]:
    """Number of groups that cross dev/test, cross folds, or mix 'together' in (info only)."""
    binary = splits[splits["split"] != "together"]
    dev = splits[splits["split"] == "dev"]
    mixed = splits.groupby("group")["split"].agg(lambda s: "together" in set(s) and len(set(s)) > 1)
    return {
        "dev_test": int((binary.groupby("group")["split"].nunique() > 1).sum()),
        "folds": int((dev.groupby("group")["fold"].nunique() > 1).sum()),
        "together": int(mixed.sum()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write manifest and frozen splits")
    b.add_argument("--root", type=Path, default=ROOT)
    b.add_argument("--force", action="store_true", help="overwrite existing splits")
    sub.add_parser("show", help="print the split summary")
    args = ap.parse_args(argv)

    if args.cmd == "show":
        print(summary(load_splits()))
        return
    if SPLITS.exists() and not args.force:
        ap.exit(1, f"{SPLITS} exists and is frozen; use --force only with a new VERSION\n")
    df = scan(args.root)
    if df.empty:
        ap.exit(1, f"no labelled photos under {args.root}\n")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    splits = make_splits(df)
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLITS, index=False)
    print(summary(splits))
    print(f"-> {MANIFEST}\n-> {SPLITS}")


if __name__ == "__main__":
    main()
