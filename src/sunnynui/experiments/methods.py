"""Methods the runner can evaluate, by name: a plain dict, no factory framework.

Every method follows the sklearn shape: ``fit(paths, labels)`` and
``predict_proba(paths) -> p(sunny)``, so ``evaluate.py`` scores them all alike.
Feature methods cache their per-image features in ``outputs/cache/`` keyed by the
feature parameters, so a sweep over classifier settings computes features once.

Add a method: subclass ``FeatureMethod`` (implement ``feature``) or write a class
with the two methods, then register it in ``METHODS``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sunnynui.tracking import OUTPUTS

CACHE = OUTPUTS / "cache"


def load_rgb(path: str | Path, max_side: int = 512) -> np.ndarray:
    """RGB uint8 array, EXIF rotation applied, longest side at most ``max_side``."""
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side))
        return np.asarray(img)


class Majority:
    """Always the training prior: the floor every real method must beat (e02)."""

    def __init__(self, **_):
        self.p = 0.5

    def fit(self, paths, labels):
        self.p = float(np.mean(np.asarray(labels) == "sunny"))
        return self

    def predict_proba(self, paths):
        return np.full(len(paths), self.p)


class FeatureMethod:
    """Per-image features (cached) + an sklearn classifier with ``predict_proba``."""

    #: parameters that change the features (and so the cache key)
    feature_params: tuple[str, ...] = ()

    def __init__(self, **params):
        self.params = params
        self.clf = None

    # --- to implement -----------------------------------------------------------
    def feature(self, rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def classifier(self):
        raise NotImplementedError

    # --- shared -----------------------------------------------------------------
    def cache_file(self) -> Path:
        key = {k: self.params.get(k) for k in self.feature_params}
        key["method"] = type(self).__name__
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        return CACHE / f"{type(self).__name__.lower()}-{digest}.npz"

    def features(self, paths) -> np.ndarray:
        file = self.cache_file()
        cached: dict[str, np.ndarray] = {}
        if file.exists():
            with np.load(file) as z:
                cached = dict(zip(z["paths"].tolist(), z["X"], strict=True))
        missing = [p for p in paths if p not in cached]
        max_side = int(self.params.get("max_side", 512))
        for p in missing:
            cached[p] = self.feature(load_rgb(p, max_side))
        if missing:
            file.parent.mkdir(parents=True, exist_ok=True)
            keys = sorted(cached)
            np.savez_compressed(file, paths=np.array(keys), X=np.stack([cached[k] for k in keys]))
        return np.stack([cached[p] for p in paths])

    def fit(self, paths, labels):
        self.clf = self.classifier()
        self.clf.fit(self.features(list(paths)), (np.asarray(labels) == "sunny").astype(int))
        return self

    def predict_proba(self, paths):
        return self.clf.predict_proba(self.features(list(paths)))[:, 1]


class ColorHist(FeatureMethod):
    """a01: joint colour histogram (HSV or Lab), Hellinger-normalised, RBF-SVM.

    Answers: can fur colour alone tell the cats apart?
    """

    feature_params = ("space", "bins", "max_side")

    def feature(self, rgb):
        import cv2

        space = self.params.get("space", "hsv")
        bins = list(self.params.get("bins", [8, 4, 4]))
        if space == "hsv":
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            ranges = [0, 180, 0, 256, 0, 256]
        elif space == "lab":
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            ranges = [0, 256, 0, 256, 0, 256]
        else:
            raise ValueError(f"unknown colour space {space}")
        hist = cv2.calcHist([img], [0, 1, 2], None, bins, ranges).flatten()
        hist /= hist.sum() or 1.0
        return np.sqrt(hist).astype(np.float32)  # Hellinger: sqrt of L1-normalised

    def classifier(self):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import SVC

        # SVC(probability=True) is deprecated since scikit-learn 1.9; this is its replacement.
        svc = SVC(
            C=float(self.params.get("C", 1.0)),
            gamma=self.params.get("gamma", "scale"),
            class_weight="balanced",
        )
        return CalibratedClassifierCV(svc, ensemble=True, cv=5)


METHODS = {
    "majority": Majority,
    "color_hist": ColorHist,
}


def build(name: str, params: dict):
    try:
        return METHODS[name](**params)
    except KeyError:
        raise ValueError(f"unknown method {name}; known: {', '.join(METHODS)}") from None
