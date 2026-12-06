"""Fur patches on the 3D body scans (experiment c02).

    uv run python -m sunnynui.threed.patches -c configs/c02_fur_patches.yaml [--mode offline]

For each cat: load the textured scan, cut off the floor (``mesh.py``), smooth the colours over
the surface, and cluster them jointly for both cats into ``k`` patch classes (k = 3: dark,
orange, white). Single texels show hair strands and shadow; a patch is a property of an *area*,
hence voxel means (``voxel``) followed by neighbour averaging (``radius``). Hue counts
``ab_weight`` times more than lightness, so orange separates from dark brown at equal L.

Writes ``data/derived/3d/<cat>/patches.npz`` (vertices, colours, labels; gitignored) and a
top-down figure to ``docs/report/img/private/`` (cat images stay private). Class shares and
the config go to W&B group ``c02``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from sunnynui.threed.mesh import Scan, find_obj, fit_floor, load_scan, remove_floor

OUT = Path("data/derived/3d")
FIGURE = Path("docs/report/img/private/c02_patches.png")
NAMES = {3: ["dark", "orange", "white"]}  # classes sorted by lightness


def smooth_lab(scan: Scan, voxel: float = 0.005, radius: float = 0.01) -> np.ndarray:
    """Per-vertex Lab colour averaged over the surface patch around it."""
    from scipy.spatial import cKDTree
    from skimage.color import rgb2lab

    lab = rgb2lab(scan.colors[None])[0]
    key = np.floor(scan.vertices / voxel).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    cnt = np.bincount(inv, minlength=n)[:, None]
    centre = np.zeros((n, 3))
    colour = np.zeros((n, 3))
    np.add.at(centre, inv, scan.vertices)
    np.add.at(colour, inv, lab)
    centre /= cnt
    colour /= cnt
    neighbours = cKDTree(centre).query_ball_point(centre, radius)
    smooth = np.array([colour[nb].mean(axis=0) for nb in neighbours])
    return smooth[inv]


def fit_classes(features: list[np.ndarray], k: int, ab_weight: float, seed: int = 0):
    """Joint k-means over all cats; returns ``(predict, centres)`` with classes sorted by L."""
    from sklearn.cluster import KMeans

    w = np.array([1.0, ab_weight, ab_weight])
    km = KMeans(k, n_init=4, random_state=seed).fit(np.concatenate(features) * w)
    order = np.argsort(km.cluster_centers_[:, 0])
    rank = np.empty(k, int)
    rank[order] = np.arange(k)

    def predict(lab: np.ndarray) -> np.ndarray:
        return rank[km.predict(lab * w)]

    return predict, km.cluster_centers_[order] / w


def topview(vertices: np.ndarray, values: np.ndarray, res: float = 0.002, fill=np.nan):
    """Rasterise the scan seen from above (y up): each pixel shows the highest vertex in it."""
    xz = vertices[:, [2, 0]]
    ij = ((xz - xz.min(axis=0)) / res).astype(int)
    h, w = ij.max(axis=0) + 1
    img = np.full((h, w, *values.shape[1:]), fill, dtype=float)
    order = np.argsort(vertices[:, 1])  # higher vertices are written last and win
    img[ij[order, 0], ij[order, 1]] = values[order]
    # Sparse areas of the mesh leave empty pixels inside the outline: copy the nearest one.
    from scipy import ndimage

    hit = np.zeros((h, w), bool)
    hit[ij[:, 0], ij[:, 1]] = True
    closed = ndimage.binary_closing(np.pad(hit, 2), iterations=2)[2:-2, 2:-2]  # pad: no edge loss
    inside = closed & ~hit
    if inside.any():
        _, (ri, ci) = ndimage.distance_transform_edt(~hit, return_indices=True)
        img[inside] = img[ri[inside], ci[inside]]
    return img


def figure(results: dict, centres: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.color import lab2rgb

    palette = np.vstack([np.clip(lab2rgb(centres[None])[0], 0, 1), [1, 1, 1]])
    k = len(centres)
    fig, axes = plt.subplots(len(results), 2, figsize=(9, 4.5 * len(results)))
    for row, (cat, r) in zip(np.atleast_2d(axes), results.items(), strict=True):
        tex = topview(r["scan"].vertices, r["scan"].colors)
        row[0].imshow(np.nan_to_num(tex, nan=1.0))
        row[0].set_title(f"{cat.capitalize()}: Textur von oben")
        lab = topview(r["scan"].vertices, r["labels"].astype(float), fill=k).astype(int)
        row[1].imshow(palette[lab])
        names = NAMES.get(k, [str(i) for i in range(k)])
        shares = ", ".join(f"{n} {s:.0%}" for n, s in zip(names, r["shares"], strict=True))
        row[1].set_title(shares)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(conf: dict, mode: str | None = None) -> dict:
    p = conf["params"]
    scans, feats = {}, {}
    for cat, opts in conf["cats"].items():
        scan = load_scan(find_obj(cat))
        cut = remove_floor(scan, fit_floor(scan), float(opts["floor_cut"]))
        scans[cat] = cut
        feats[cat] = smooth_lab(cut, float(p["voxel"]), float(p["radius"]))
        print(f"{cat}: {len(scan.vertices):,} -> {len(cut.vertices):,} vertices without floor")
    k = int(p["k"])
    predict, centres = fit_classes(list(feats.values()), k, float(p["ab_weight"]))
    names = NAMES.get(k, [str(i) for i in range(k)])
    results, metrics = {}, {}
    for cat, scan in scans.items():
        labels = predict(feats[cat])
        shares = np.bincount(labels, minlength=k) / len(labels)
        results[cat] = {"scan": scan, "labels": labels, "shares": shares}
        out = OUT / cat
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "patches.npz",
            vertices=scan.vertices,
            triangles=scan.triangles,
            colors=scan.colors,
            lab=feats[cat],
            labels=labels,
        )
        metrics.update({f"{cat}/share_{n}": float(s) for n, s in zip(names, shares, strict=True)})
        print(f"{cat}: " + ", ".join(f"{n} {s:.1%}" for n, s in zip(names, shares, strict=True)))
    for n, c in zip(names, centres, strict=True):
        print(f"class {n}: L {c[0]:.1f}  a {c[1]:.1f}  b {c[2]:.1f}")
    figure(results, centres, FIGURE)
    print(f"-> {OUT}/<cat>/patches.npz, {FIGURE}")

    from sunnynui import tracking

    name = tracking.run_name(conf["id"], "fur-patches", params=sorted(p.items()))
    run = tracking.init(conf["id"], conf, name, mode=mode)
    run.log(metrics)
    run.finish()
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", type=Path, default=Path("configs/c02_fur_patches.yaml"))
    ap.add_argument("--mode", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.mode)


if __name__ == "__main__":
    main()
