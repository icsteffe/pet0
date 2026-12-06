"""Figures for the report and slides (no cat photos, so they are committed).

    uv run python -m sunnynui.figures            # all figures -> docs/report/img/fig_*.pdf
    uv run python -m sunnynui.figures --only luma

Every figure is rebuilt from the run outputs (``outputs/runs/<name>/oof.csv``, 5-fold CV on
``personal_v2``), the Luma labels (``data/labels/visits.csv``) and the c02 patch maps, so the
figures stay in sync with the numbers. Labels are German (report language).

Colour follows the entity in every figure (palette validated with the dataviz skill's
``validate_palette.js``; the three hues pass all pairs for colour-vision deficiency):
colour histogram a01 = blue, SIFT a02 = aqua, DINOv2 = orange, other methods = grey, and the
Petlibro Luma = dark neutral (the reference to beat). The cats are yellow (Sunny) and magenta (Nui),
and the fur classes use their own cluster colours. Orange and aqua are below 3:1 against white, so
every mark carries a direct text label.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sunnynui import evaluate  # noqa: E402

OUT = Path("docs/report/img")
RUNS = Path("outputs/runs")
LUMA_INDEX = Path("data/raw/luma/visits.csv")
LUMA_LABELS = Path("data/labels/visits.csv")
PATCHES = Path("data/derived/3d")

# --- palette (light mode, print) -------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
OTHER = "#b5b5b5"
LUMA = "#3d3d3d"
SUNNY, NUI = "#f2a600", "#ee7fac"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1}
SEQ_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

DINO = "b01-embedding-C1.00-backbonevit_small_patch14_dinov2.lvd142m-crop{}-headlogreg-max_side512"
HIST = "a01-color-hist-C1.00-bins8x4x4-crop{}-max_side512-spacehsv"
SIFT = "a02-sift-bovw-C1.00-crop{}-detectordense-k1024-max_side512-rootsift1-step12-tfidf1"
CROPS = {"none": "Ganzes Foto", "box": "Box", "mask": "Maske"}


@dataclass
class Method:
    label: str
    run: str
    color: str
    alpha: float = 1.0


DEV_METHODS = [
    Method("Mehrheitsklasse", "e02-majority", OTHER),
    Method(
        "ResNet-50 + kNN",
        "b01-embedding-C1.00-backboneresnet50.a1_in1k-headknn-k5-max_side512",
        OTHER,
    ),
    Method(
        "ResNet-50 + log. Regr.",
        "b01-embedding-C1.00-backboneresnet50.a1_in1k-headlogreg-max_side512",
        OTHER,
    ),
    Method(
        "CLIP ViT-B/32 + log. Regr.",
        "b01-embedding-C1.00-backbonevit_base_patch32_clip_224.laion2b-headlogreg-max_side512",
        OTHER,
    ),
    Method("Farbhistogramm (Foto)", HIST.format("none"), BLUE, 0.45),
    Method("Farbhistogramm (Maske)", HIST.format("mask"), BLUE),
    Method("SIFT-BoVW (Foto)", SIFT.format("none"), AQUA, 0.45),
    Method("SIFT-BoVW (Maske)", SIFT.format("mask"), AQUA),
    Method("DINOv2 (Foto)", DINO.format("none"), ORANGE, 0.45),
    Method("DINOv2 (Maske)", DINO.format("mask"), ORANGE),
]


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def save(fig, name: str, out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fig_{name}.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)  # for quick viewing and slides
    plt.close(fig)
    print(f"-> {path}")
    return path


# --- data -----------------------------------------------------------------------------
def oof(run: str) -> pd.DataFrame:
    path = RUNS / run / "oof.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the experiment first")
    return pd.read_csv(path)


def fold_scores(df: pd.DataFrame, metric: str = "bal_acc") -> np.ndarray:
    return np.array(
        [evaluate.compute(g["label"], g["p_sunny"])[metric] for _, g in df.groupby("fold")]
    )


def luma_table() -> pd.DataFrame:
    """Labelled Luma visits with the Luma's own guess (clear visits only)."""
    v = pd.read_csv(LUMA_INDEX, dtype={"visit_id": str})
    lab = pd.read_csv(LUMA_LABELS, dtype={"visit_id": str})
    d = v.merge(lab, on="visit_id")
    d = d[d["cat"].isin(["sunny", "nui"])].copy()
    d["luma"] = d["luma_label"].str.lower()
    t = pd.to_datetime(d["time_utc"], format="ISO8601", utc=True).dt.tz_convert("Europe/Zurich")
    d["local"] = t
    d["night"] = (t.dt.hour >= 22) | (t.dt.hour < 7)
    return d


# --- figures --------------------------------------------------------------------------
def fig_dev_methods() -> None:
    """Balanced accuracy of every method on the dev benchmark (mean ± std over 5 folds)."""
    rows = []
    for m in DEV_METHODS:
        s = fold_scores(oof(m.run))
        rows.append((m, s.mean(), s.std()))
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    y = np.arange(len(rows))
    for i, (m, mean, std) in enumerate(rows):
        ax.barh(i, mean, height=0.62, color=m.color, alpha=m.alpha, zorder=2)
        ax.errorbar(mean, i, xerr=std, color=TEXT2, lw=1, capsize=2.5, zorder=3)
        ax.text(mean + std + 0.012, i, f"{mean:.2f}", va="center", color=TEXT, fontsize=8)
    ax.set_yticks(y, [m.label for m, _, _ in rows])
    ax.set_ylim(-0.9, len(rows) - 0.4)
    ax.set_xlim(0.3, 1.12)
    ax.set_xlabel("Balancierte Genauigkeit (5 Folds, Mittel ± Std.)")
    ax.grid(axis="y", visible=False)
    for x, txt, ls in [(0.5, "Zufall", "--"), (0.95, "Ziel 95 %", ":")]:
        ax.axvline(x, color=TEXT2, lw=1, ls=ls, zorder=1)
        ax.text(x + 0.006, -0.62, txt, ha="left", va="center", color=TEXT2, fontsize=7.5)
    ax.set_title("Verfahren im Vergleich (Entwicklungsdaten, persönliche Fotos)")
    save(fig, "dev_methods")


def fig_background() -> None:
    """b03: the same three methods on full photo, box and mask."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(CROPS))
    for label, run, color in [
        ("DINOv2", DINO, ORANGE),
        ("Farbhistogramm", HIST, BLUE),
        ("SIFT-BoVW", SIFT, AQUA),
    ]:
        means = [fold_scores(oof(run.format(c))).mean() for c in CROPS]
        ax.plot(x, means, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
        ax.text(
            x[-1] + 0.12,
            means[-1],
            f"{label}  {means[-1]:.2f}",
            va="center",
            color=TEXT,
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
        ax.text(
            x[0] - 0.12,
            means[0],
            f"{means[0]:.2f}",
            va="center",
            ha="right",
            color=TEXT2,
            fontsize=8,
        )
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.text(-0.4, 0.505, "Zufall", ha="left", va="bottom", color=TEXT2, fontsize=8)
    ax.set_xticks(x, list(CROPS.values()))
    ax.set_xlim(-0.45, 2.95)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Balancierte Genauigkeit")
    ax.grid(axis="x", visible=False)
    ax.set_title("Ohne Hintergrund: Wer erkennt die Katze wirklich?")
    save(fig, "background")


def fig_coverage() -> None:
    """Accuracy when the least confident predictions are passed to the review queue."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    abstain = np.linspace(0, 0.4, 41)
    ax.fill_between([0, 0.10], 0.95, 1.005, color=GRID, zorder=0)
    ax.text(
        0.004,
        0.94,
        "Zielbereich (≥ 95 % bei ≤ 10 %)",
        color=TEXT2,
        fontsize=7.5,
        ha="left",
        va="top",
    )
    for label, run, color, ls, va in [
        ("DINOv2 (Maske)", DINO.format("mask"), ORANGE, "-", "bottom"),
        ("DINOv2 (Foto)", DINO.format("none"), ORANGE, (0, (4, 2)), "top"),
        ("SIFT-BoVW (Maske)", SIFT.format("mask"), AQUA, "-", "center"),
        ("Farbhistogramm (Maske)", HIST.format("mask"), BLUE, "-", "center"),
    ]:
        d = oof(run)
        y = evaluate.to_binary(d["label"])
        acc = [evaluate.coverage_accuracy(y, d["p_sunny"].to_numpy(), 1 - a) for a in abstain]
        ax.plot(abstain, acc, color=color, lw=2, ls=ls)
        ax.text(abstain[-1] + 0.008, acc[-1], label, va=va, color=TEXT, fontsize=8)
    ax.set_xlim(0, 0.58)
    ax.set_ylim(0.4, 1.03)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Anteil an die Prüf-Warteschlange (unsicherste zuerst)")
    ax.set_ylabel("Genauigkeit der übrigen")
    ax.set_title("Genauigkeit gegen Enthaltung (Entwicklungsdaten)")
    save(fig, "coverage")


def fig_luma_confusion() -> None:
    d = luma_table()
    cats = ["sunny", "nui"]
    m = np.array([[((d["cat"] == t) & (d["luma"] == p)).sum() for p in cats] for t in cats])
    share = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            dark = share[i, j] > 0.55
            ax.text(
                j,
                i,
                f"{share[i, j]:.0%}\n({m[i, j]})",
                ha="center",
                va="center",
                color="white" if dark else TEXT,
                fontsize=10,
            )
    ax.set_xticks([0, 1], ["Sunny", "Nui"])
    ax.set_yticks([0, 1], [f"Sunny\n(n={m[0].sum()})", f"Nui\n(n={m[1].sum()})"])
    ax.set_xlabel("Luma sagt")
    ax.set_ylabel("Tatsächlich (Label)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    acc = np.trace(m) / m.sum()
    ax.set_title(f"Petlibro Luma: {acc:.0%} richtig")
    save(fig, "luma_confusion")


def fig_luma_recall() -> None:
    """Share of each cat's visits the Luma attributes correctly, day vs. night."""
    d = luma_table()
    groups = [
        ("Tag (7–22 h)", ~d["night"]),
        ("Nacht (22–7 h)", d["night"]),
        ("Gesamt", d["night"] | ~d["night"]),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(groups))
    w = 0.36
    for k, (cat, name, color) in enumerate([("sunny", "Sunny", SUNNY), ("nui", "Nui", NUI)]):
        for i, (_, mask) in enumerate(groups):
            g = d[mask & (d["cat"] == cat)]
            r = (g["luma"] == cat).mean()
            xi = i + (k - 0.5) * (w + 0.03)
            ax.bar(xi, r, width=w, color=color, zorder=2)
            ax.text(
                xi,
                r - 0.02,
                f"{r:.0%}\nn={len(g)}",
                ha="center",
                va="top",
                fontsize=7.5,
                color=TEXT,
                zorder=4,  # inside the bar top: never crosses the 50 % line
            )
        ax.bar(0, 0, color=color, label=name)  # legend handle
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Richtig erkannte Besuche")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.02))
    ax.set_title("Luma: Erkennungsrate pro Katze", pad=14)
    save(fig, "luma_recall")


def fig_luma_weekly() -> None:
    d = luma_table()
    week = d["local"].dt.tz_localize(None).dt.to_period("W")
    g = d.groupby(week).apply(
        lambda x: pd.Series({"acc": (x["luma"] == x["cat"]).mean(), "n": len(x)})
    )
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(g))
    ax.plot(x, g["acc"], color=LUMA, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
    overall = (d["luma"] == d["cat"]).mean()
    for i, (a, n) in enumerate(zip(g["acc"], g["n"], strict=True)):
        above = a > overall  # labels away from the reference lines
        ax.text(
            i,
            a + (0.04 if above else -0.04),
            f"{a:.0%}\nn={int(n)}",
            ha="center",
            va="bottom" if above else "top",
            fontsize=7.5,
            color=TEXT,
            zorder=4,
        )
    ax.axhline(overall, color=TEXT2, lw=1, ls=":")
    ax.text(
        -0.35,
        overall + 0.01,
        f"gesamt {overall:.0%}",
        ha="left",
        va="bottom",
        color=TEXT2,
        fontsize=8,
    )
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
    ax.set_xticks(x, [p.start_time.strftime("%d.%m.") for p in g.index])
    ax.set_xlabel("Woche ab")
    ax.set_ylim(0.25, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Genauigkeit der Luma")
    ax.grid(axis="x", visible=False)
    ax.set_title("Luma-Erkennung pro Woche")
    save(fig, "luma_weekly")


def fig_fur_shares() -> None:
    """c02: share of dark / orange / white on each scanned cat (stacked, 2 px gaps)."""
    from skimage.color import lab2rgb

    data = {}
    for cat in ("sunny", "nui"):
        z = np.load(PATCHES / cat / "patches.npz")
        lab, labels = z["lab"], z["labels"]
        data[cat] = (
            np.bincount(labels, minlength=3) / len(labels),
            [lab[labels == k].mean(0) for k in range(3)],
        )
    centres = np.mean([data[c][1] for c in data], axis=0)
    colors = np.clip(lab2rgb(np.array(centres)[None])[0], 0, 1)
    names = ["dunkel", "orange", "weiss"]
    fig, ax = plt.subplots(figsize=(5.6, 2.3))
    for i, cat in enumerate(["sunny", "nui"]):
        left = 0.0
        for k in range(3):
            s = data[cat][0][k]
            ax.barh(i, s, left=left, height=0.6, color=colors[k], edgecolor="white", linewidth=2)
            txt_color = "white" if k == 0 else TEXT
            if s >= 0.15:  # wide enough for an inline label
                ax.text(
                    left + s / 2,
                    i,
                    f"{names[k]} {s:.0%}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8,
                )
            else:  # narrow segment: label above it
                if k == 2:
                    ax.text(
                        1.01,
                        i,
                        f"{names[k]} {s:.0%}",
                        ha="left",
                        va="center",
                        color=TEXT,
                        fontsize=7.5,
                    )
                else:
                    ax.text(
                        left + s / 2,
                        i - 0.34,
                        f"{names[k]} {s:.0%}",
                        ha="center",
                        va="bottom",
                        color=TEXT,
                        fontsize=7.5,
                    )
            left += s
    ax.set_yticks([0, 1], ["Sunny", "Nui"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(False)
    ax.set_title("Fellklassen auf dem 3D-Scan (sichtbare Oberfläche)")
    save(fig, "fur_shares")


B06 = (
    "b06-embedding-lumav1{}-C1.00-backbonevit_small_patch14_dinov2.lvd142m"
    "-crop{}-headlogreg-max_side512"
)
A01_LUMA = "a01-color-hist-lumav1-C1.00-bins8x4x4-crop{}-max_side512-spacehsv"
LUMA_CONTROLS = [  # the cat greyed out: what the scene alone (light, time of day) gives away
    Method("Kontrolle: nur Umgebung (Farbhist.)", A01_LUMA.format("background"), OTHER),
    Method("Kontrolle: nur Umgebung (DINOv2)", B06.format("", "background"), OTHER),
]
LUMA_METHODS = [
    Method("Farbhistogramm (Luma)", A01_LUMA.format("mask"), BLUE),
    Method(
        "SIFT-BoVW (Luma)",
        "a02-sift-bovw-lumav1-C1.00-cropmask-detectordense-k1024-max_side512-rootsift1-step12-tfidf1",
        AQUA,
    ),
    Method("DINOv2: nur Fotos", B06.format("-trainextra", "mask"), ORANGE, 0.45),
    Method("DINOv2: nur Luma", B06.format("", "mask"), ORANGE),
    Method("DINOv2: Luma + Fotos", B06.format("-trainboth", "mask"), ORANGE, 0.7),
]


def luma_fold_scores(df: pd.DataFrame, metric: str = "bal_acc") -> np.ndarray:
    """The Luma's own guess scored on the same folds as a method."""
    p = df["luma"].map({"sunny": 1.0, "nui": 0.0}).fillna(0.5)
    return fold_scores(df.assign(p_sunny=p), metric)


def fig_luma_methods() -> None:
    """Own methods vs. the Petlibro Luma on the same Luma visits (5-fold CV, dev part)."""
    rows, luma = [], None
    for m in LUMA_CONTROLS + LUMA_METHODS:
        try:
            d = oof(m.run)
        except FileNotFoundError:
            print(f"  (missing {m.run}, left out)")
            continue
        hatch = "////" if m in LUMA_CONTROLS else None
        rows.append((m.label, fold_scores(d), m.color, m.alpha, hatch))
        luma = luma_fold_scores(d)  # identical visits and folds in every run
    if luma is None:
        raise FileNotFoundError("no Luma runs (b06 / a01 / a02 on luma_v1) yet")
    rows.insert(0, ("Petlibro Luma (eigene Erkennung)", luma, LUMA, 1.0, None))
    fig, ax = plt.subplots(figsize=(6.3, 0.42 * len(rows) + 1.1))
    for i, (_, s, color, alpha, hatch) in enumerate(rows):
        ax.barh(
            i,
            s.mean(),
            height=0.62,
            color=color,
            alpha=alpha,
            hatch=hatch,
            edgecolor="white" if hatch else None,
            linewidth=0,
            zorder=2,
        )
        ax.errorbar(s.mean(), i, xerr=s.std(), color=TEXT2, lw=1, capsize=2.5, zorder=3)
        ax.text(
            s.mean() + s.std() + 0.012, i, f"{s.mean():.2f}", va="center", color=TEXT, fontsize=8
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.set_xlim(0.3, 1.12)
    for x, txt, ls in [(0.5, "Zufall", "--"), (0.95, "Ziel 95 %", ":")]:
        ax.axvline(x, color=TEXT2, lw=1, ls=ls, zorder=1)
        ax.text(x + 0.006, -0.62, txt, ha="left", va="center", color=TEXT2, fontsize=7.5)
    ax.set_xlabel("Balancierte Genauigkeit auf denselben Luma-Besuchen (5 Folds, Mittel ± Std.)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Eigene Verfahren gegen die Petlibro-Erkennung (Luma-Bilder)")
    save(fig, "luma_methods")


def fig_luma_coverage() -> None:
    """Accuracy vs. abstain on Luma visits; the Luma itself has no confidence (one point).

    The grey target zone (≥ 95 % at ≤ 10 % abstain) is explained in the caption: a label would
    cross the curves here.
    """
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    abstain = np.linspace(0, 0.4, 41)
    ax.fill_between([0, 0.10], 0.95, 1.005, color=GRID, zorder=0)
    luma_acc, ends = None, []
    shown = ("SIFT-BoVW (Luma)", "DINOv2: nur Luma", "DINOv2: nur Fotos")
    for m in LUMA_METHODS:
        if m.label not in shown:
            continue
        try:
            d = oof(m.run)
        except FileNotFoundError:
            continue
        y = evaluate.to_binary(d["label"])
        acc = [evaluate.coverage_accuracy(y, d["p_sunny"].to_numpy(), 1 - a) for a in abstain]
        ax.plot(abstain, acc, color=m.color, lw=2, alpha=max(m.alpha, 0.55))
        ends.append([acc[-1], m.label])
        luma_acc = (d["luma"] == d["label"]).mean()
    if luma_acc is None:
        raise FileNotFoundError("no Luma runs yet")
    ends.sort(reverse=True)  # spread end labels so lines ending together stay readable
    for k in range(1, len(ends)):
        ends[k][0] = min(ends[k][0], ends[k - 1][0] - 0.035)
    for yv, label in ends:
        ax.text(abstain[-1] + 0.008, yv, label, va="center", color=TEXT, fontsize=8)
    ax.plot(
        [0], [luma_acc], marker="o", ms=9, color=LUMA, mec="white", mew=2, zorder=4, clip_on=False
    )
    ax.text(
        0.012,
        luma_acc - 0.03,
        f"Petlibro Luma {luma_acc:.0%}\n(keine Enthaltung möglich)",
        va="top",
        color=TEXT,
        fontsize=8,
    )
    ax.set_xlim(0, 0.62)
    ax.set_ylim(0.4, 1.03)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Anteil an die Prüf-Warteschlange (unsicherste zuerst)")
    ax.set_ylabel("Genauigkeit der übrigen")
    ax.set_title("Genauigkeit gegen Enthaltung (Luma-Besuche)")
    save(fig, "luma_coverage")


FIGURES = {
    "dev": [fig_dev_methods, fig_background, fig_coverage],
    "luma": [
        fig_luma_confusion,
        fig_luma_recall,
        fig_luma_weekly,
        fig_luma_methods,
        fig_luma_coverage,
    ],
    "3d": [fig_fur_shares],
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=sorted(FIGURES), action="append")
    args = ap.parse_args(argv)
    style()
    for group in args.only or FIGURES:
        for fn in FIGURES[group]:
            try:
                fn()
            except FileNotFoundError as e:
                print(f"skip {fn.__name__}: {e}")


if __name__ == "__main__":
    main()
