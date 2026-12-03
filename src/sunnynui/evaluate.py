"""Shared metrics, identical for every method of tracks A, B and C.

Every method outputs ``p(sunny)`` per image. From that and the true labels
(1 = sunny, 0 = nui) come the numbers the project's success criteria use:
accuracy, balanced accuracy, recall per cat, macro-F1, ROC-AUC, log-loss, ECE,
and the coverage-accuracy curve: the accuracy left when the least confident
images are abstained on (target: >= 95 % accuracy at <= 10 % abstain).
"""

from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

POSITIVE = "sunny"
NEGATIVE = "nui"
COVERAGES = (1.0, 0.95, 0.9, 0.8)


def to_binary(labels) -> np.ndarray:
    """``sunny`` -> 1, ``nui`` -> 0."""
    labels = np.asarray(labels)
    unknown = set(labels) - {POSITIVE, NEGATIVE}
    if unknown:
        raise ValueError(f"only sunny/nui can be scored, got {sorted(unknown)}")
    return (labels == POSITIVE).astype(int)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the predicted class's confidence."""
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5).astype(int) == y
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def coverage_accuracy(y: np.ndarray, p: np.ndarray, coverage: float) -> float:
    """Accuracy on the ``coverage`` share of images the model is most confident on.

    Images tied at the cut-off count with their mean accuracy (the expectation of a
    random tie-break), so the result does not depend on the order of the images.
    """
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    k = max(1, int(round(coverage * len(y))))
    cut = np.sort(conf)[::-1][k - 1]
    above, tied = conf > cut, conf == cut
    n_tied_kept = k - int(above.sum())
    total = correct[above].sum() + n_tied_kept * correct[tied].mean()
    return float(total / k)


def compute(labels, p_sunny) -> dict[str, float]:
    """All metrics for one set of predictions."""
    y = to_binary(labels)
    p = np.clip(np.asarray(p_sunny, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    out = {
        "acc": skm.accuracy_score(y, pred),
        "bal_acc": skm.balanced_accuracy_score(y, pred),
        "recall_sunny": skm.recall_score(y, pred, pos_label=1, zero_division=0),
        "recall_nui": skm.recall_score(y, pred, pos_label=0, zero_division=0),
        "f1_macro": skm.f1_score(y, pred, average="macro", zero_division=0),
        "log_loss": skm.log_loss(y, p, labels=[0, 1]),
        "ece": ece(y, p),
    }
    out["auc"] = skm.roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")
    for c in COVERAGES[1:]:
        out[f"acc_at_cov{int(c * 100)}"] = coverage_accuracy(y, p, c)
    return {k: float(v) for k, v in out.items()}


def aggregate(per_fold: list[dict[str, float]]) -> dict[str, float]:
    """Mean and std over folds, as ``<metric>_mean`` / ``<metric>_std``."""
    out = {}
    for key in per_fold[0]:
        vals = np.array([f[key] for f in per_fold], dtype=float)
        out[f"{key}_mean"] = float(np.nanmean(vals))
        out[f"{key}_std"] = float(np.nanstd(vals))
    return out


def confusion(labels, p_sunny) -> np.ndarray:
    """2x2 counts, rows true (sunny, nui), columns predicted (sunny, nui)."""
    y = to_binary(labels)
    pred = (np.asarray(p_sunny) >= 0.5).astype(int)
    return skm.confusion_matrix(y, pred, labels=[1, 0])
