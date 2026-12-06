"""Manifest and leak-free splits of the labelled personal photos (experiment e02).

    uv run python -m sunnynui.data.dataset build --link-embeddings outputs/cache/<dinov2>.npz
    uv run python -m sunnynui.data.dataset show [--version personal_v1]

The manifest ``data/manifests/<version>.csv`` lists every photo in the class folders
``cat_sunny``, ``cat_nui`` and ``cat_together`` with its sha1, size, EXIF time and a
perceptual hash. The splits file ``data/splits/<version>.csv`` adds ``group``, ``split``
(``dev``, ``test`` or ``together``) and ``fold`` (0-4 for dev, -1 otherwise).

**Groups stop leakage.** Near-identical photos (bursts, edits, re-exports) in training and
test would measure memorisation. Most photos lost their EXIF time on export, so photos are
grouped when their difference hash differs in at most ``DHASH_MAX_BITS`` of 64 bits, or when
both have EXIF times less than ``BURST_SECONDS`` apart.

Since ``personal_v2``, photos of the **same session** are linked too: the same spot,
light and minute, but a different pose or framing, which the hash misses. These are linked
when the cosine similarity of their DINOv2 features is at least ``LINK_SIM`` (chosen by
looking at pairs, see docs/experiments/e03_session_leak.md). Splits never cut through a
group - the personal-photo version of "split by visit" in CLAUDE.md.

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
LINK_SIM = 0.78
# personal_v1 (e02): hash/time groups only; leaks same-session photos across folds (e03).
VERSION = "personal_v2"
ROOT = Path("data/raw/personal")


def manifest_path(version: str = VERSION) -> Path:
    return Path(f"data/manifests/{version}.csv")


def splits_path(version: str = VERSION) -> Path:
    return Path(f"data/splits/{version}.csv")


MANIFEST = manifest_path()
SPLITS = splits_path()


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


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    """Path -> feature vector from a feature cache (``outputs/cache/*.npz``)."""
    with np.load(path) as z:
        return dict(zip(z["paths"].tolist(), z["X"], strict=True))


def assign_groups(
    df: pd.DataFrame,
    max_bits: int = DHASH_MAX_BITS,
    burst_seconds: int = BURST_SECONDS,
    embeddings: dict[str, np.ndarray] | None = None,
    min_sim: float = LINK_SIM,
) -> np.ndarray:
    """Group id per row: connected components of 'near-duplicate, same burst or session'."""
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
    if embeddings is not None:
        missing = [p for p in df["path"] if p not in embeddings]
        if missing:
            raise ValueError(f"{len(missing)} photos have no embedding, e.g. {missing[0]}")
        E = np.stack([embeddings[p] for p in df["path"]]).astype(float)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        sim = E @ E.T
        for i, j in zip(*np.nonzero(np.triu(sim, k=1) >= min_sim), strict=True):
            uf.union(int(i), int(j))
    roots = [uf.find(i) for i in range(n)]
    _, ids = np.unique(roots, return_inverse=True)
    return ids


def make_splits(
    df: pd.DataFrame,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
    embeddings: dict[str, np.ndarray] | None = None,
    min_sim: float = LINK_SIM,
) -> pd.DataFrame:
    """Add ``group``, ``split`` and ``fold``: ~1/n_folds test, the rest in n_folds folds."""
    from sklearn.model_selection import StratifiedGroupKFold

    out = df.copy()
    out["group"] = assign_groups(out, embeddings=embeddings, min_sim=min_sim)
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
    b.add_argument("--version", default=VERSION)
    b.add_argument("--link-embeddings", type=Path, help="feature cache (.npz) to link sessions")
    b.add_argument("--link-sim", type=float, default=LINK_SIM)
    b.add_argument("--force", action="store_true", help="overwrite existing splits")
    show = sub.add_parser("show", help="print the split summary")
    show.add_argument("--version", default=VERSION)
    args = ap.parse_args(argv)

    if args.cmd == "show":
        print(summary(load_splits(splits_path(args.version))))
        return
    manifest, splits_file = manifest_path(args.version), splits_path(args.version)
    if splits_file.exists() and not args.force:
        ap.exit(1, f"{splits_file} exists and is frozen; build a new --version instead\n")
    df = scan(args.root)
    if df.empty:
        ap.exit(1, f"no labelled photos under {args.root}\n")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False)
    emb = load_embeddings(args.link_embeddings) if args.link_embeddings else None
    splits = make_splits(df, embeddings=emb, min_sim=args.link_sim)
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(splits_file, index=False)
    print(summary(splits))
    print(f"-> {manifest}\n-> {splits_file}")


if __name__ == "__main__":
    main()
