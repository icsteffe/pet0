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


def load_rgb(path: str | Path, max_side: int = 512, crop: str = "none", det=None) -> np.ndarray:
    """RGB uint8 array, EXIF rotation applied, longest side at most ``max_side``.

    With ``crop`` (``box`` or ``mask``, see ``vision/detect.py``) the cat is cut out at
    up to 2048 px first, then scaled, so a small cat in a big photo keeps its detail.
    """
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if crop == "none":
            img.thumbnail((max_side, max_side))
            return np.asarray(img)
        from sunnynui.vision.detect import apply_crop

        img.thumbnail((2048, 2048))
        cut = Image.fromarray(apply_crop(np.asarray(img), det, crop))
        cut.thumbnail((max_side, max_side))
        return np.asarray(cut)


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
    cache_version = 0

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
        if self.params.get("crop", "none") != "none":  # keeps the uncropped caches valid
            key["crop"] = self.params["crop"]
        if self.cache_version:  # bump when feature() changes, so old caches are not reused
            key["v"] = self.cache_version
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
        crop = self.params.get("crop", "none")
        dets = {}
        if crop != "none" and missing:
            from sunnynui.vision.detect import load_detections

            dets = load_detections()
        for p in missing:
            cached[p] = self.feature(load_rgb(p, max_side, crop, dets.get(p)))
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
    cache_version = 2  # 2: with crop=mask, the grey fill is left out of the histogram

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
        mask = None
        if self.params.get("crop") == "mask":  # count cat pixels only, not the grey fill
            from sunnynui.vision.detect import GREY

            fg = ~(rgb == np.array(GREY, dtype=rgb.dtype)).all(axis=-1)
            mask = fg.astype(np.uint8) if fg.any() else None
        hist = cv2.calcHist([img], [0, 1, 2], mask, bins, ranges).flatten()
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


class Embedding(FeatureMethod):
    """b01: frozen pretrained backbone (any timm model) + linear probe or kNN.

    The backbone's pooled features are cached per image, so changing the head or
    its ``C`` / ``k`` reuses them. Runs on ``userenv.device()``: the A16 on GPUhub,
    the CPU here.
    """

    feature_params = ("backbone", "max_side")

    def _model(self):
        if not hasattr(self, "_net"):
            import timm

            from sunnynui.utils import userenv

            self._device = userenv.device()
            name = self.params.get("backbone", "resnet50.a1_in1k")
            pretrained = bool(self.params.get("pretrained", True))  # False: tests only
            self._net = timm.create_model(name, pretrained=pretrained, num_classes=0).eval()
            self._net.to(self._device)
            cfg = timm.data.resolve_model_data_config(self._net)
            self._transform = timm.data.create_transform(**cfg, is_training=False)
        return self._net

    def feature(self, rgb):
        import torch
        from PIL import Image

        net = self._model()
        x = self._transform(Image.fromarray(rgb)).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            return net(x)[0].float().cpu().numpy()

    def classifier(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer, StandardScaler

        head = self.params.get("head", "logreg")
        if head == "logreg":
            clf = LogisticRegression(
                C=float(self.params.get("C", 1.0)), class_weight="balanced", max_iter=5000
            )
            return make_pipeline(StandardScaler(), clf)
        if head == "knn":
            # cosine kNN: L2-normalise, then Euclidean distance ranks like cosine
            knn = KNeighborsClassifier(n_neighbors=int(self.params.get("k", 5)), weights="distance")
            return make_pipeline(Normalizer(), knn)
        raise ValueError(f"unknown head {head}")


class SiftBovw:
    """a02: SIFT descriptors + Bag of Visual Words (Csurka et al. 2004) + chi2 classifier.

    Per image, SIFT descriptors are computed once and cached (``outputs/cache/*.pkl``).
    The vocabulary (MiniBatchKMeans with ``k`` words) is learned **inside each fold, on
    the training images only**, so no information from validation photos leaks into it.
    Each image becomes a k-bin word histogram (optionally tf-idf weighted, L1-normalised).
    The classifier approximates a chi2-kernel SVM: ``AdditiveChi2Sampler`` + logistic
    regression, which yields probabilities directly.

    Params: ``detector`` (``sift`` keypoints or ``dense`` grid with ``step``), ``rootsift``,
    ``k``, ``tfidf``, ``C``, ``max_side``, ``crop``, ``kmeans_sample`` (descriptors per image
    used to fit the vocabulary).
    """

    def __init__(self, **params):
        self.params = params

    # --- descriptors (cached per image) ------------------------------------------
    def cache_file(self) -> Path:
        keys = ("detector", "step", "max_side")
        key = {k: self.params.get(k) for k in keys}
        if self.params.get("crop", "none") != "none":
            key["crop"] = self.params["crop"]
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        return CACHE / f"sift-{digest}.pkl"

    def _describe(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sift = cv2.SIFT_create()
        fg = None
        if self.params.get("crop") == "mask":  # describe the cat only, not the grey fill
            from sunnynui.vision.detect import GREY

            fg = ~(rgb == np.array(GREY, dtype=rgb.dtype)).all(axis=-1)
            fg = fg if fg.any() else None
        if self.params.get("detector", "sift") == "dense":
            step = int(self.params.get("step", 12))
            h, w = gray.shape
            kps = [
                cv2.KeyPoint(float(x), float(y), float(step * 1.5))
                for y in range(step, h - step, step)
                for x in range(step, w - step, step)
                if fg is None or fg[y, x]
            ]
            _, desc = sift.compute(gray, kps) if kps else (None, None)
        else:
            mask = None if fg is None else fg.astype(np.uint8) * 255
            _, desc = sift.detectAndCompute(gray, mask)
        if desc is None:
            return np.zeros((0, 128), np.uint8)
        return np.clip(desc, 0, 255).astype(np.uint8)  # OpenCV SIFT values fit in uint8

    def descriptors(self, paths) -> list[np.ndarray]:
        import pickle

        file = self.cache_file()
        cached: dict[str, np.ndarray] = {}
        if file.exists():
            cached = pickle.loads(file.read_bytes())
        missing = [p for p in paths if p not in cached]
        crop = self.params.get("crop", "none")
        dets = {}
        if crop != "none" and missing:
            from sunnynui.vision.detect import load_detections

            dets = load_detections()
        max_side = int(self.params.get("max_side", 512))
        for p in missing:
            cached[p] = self._describe(load_rgb(p, max_side, crop, dets.get(p)))
        if missing:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(pickle.dumps(cached, protocol=pickle.HIGHEST_PROTOCOL))
        out = [cached[p].astype(np.float32) for p in paths]
        if self.params.get("rootsift", True):  # Arandjelovic & Zisserman 2012
            out = [np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-7)) for d in out]
        return out

    # --- vocabulary, histograms, classifier ---------------------------------------
    def _histograms(self, descs: list[np.ndarray]) -> np.ndarray:
        k = self.vocab.n_clusters
        H = np.zeros((len(descs), k), np.float32)
        for i, d in enumerate(descs):
            if len(d):
                H[i] = np.bincount(self.vocab.predict(d), minlength=k)
        if self.params.get("tfidf", True):
            H *= self.idf
        return H / np.maximum(H.sum(axis=1, keepdims=True), 1e-7)

    def fit(self, paths, labels):
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.kernel_approximation import AdditiveChi2Sampler
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        descs = self.descriptors(list(paths))
        rng = np.random.default_rng(0)
        n = int(self.params.get("kmeans_sample", 300))
        sample = np.concatenate(
            [d[rng.choice(len(d), min(n, len(d)), replace=False)] for d in descs if len(d)]
        )
        k = int(self.params.get("k", 256))
        self.vocab = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(sample)
        counts = np.stack(
            [
                np.bincount(self.vocab.predict(d), minlength=k) if len(d) else np.zeros(k)
                for d in descs
            ]
        )
        df = (counts > 0).sum(axis=0)
        self.idf = np.log((1 + len(descs)) / (1 + df)).astype(np.float32) + 1.0
        clf = LogisticRegression(
            C=float(self.params.get("C", 1.0)), class_weight="balanced", max_iter=5000
        )
        self.clf = make_pipeline(AdditiveChi2Sampler(sample_steps=2), clf)
        y = (np.asarray(labels) == "sunny").astype(int)
        self.clf.fit(self._histograms(descs), y)
        return self

    def predict_proba(self, paths):
        return self.clf.predict_proba(self._histograms(self.descriptors(list(paths))))[:, 1]


METHODS = {
    "majority": Majority,
    "color_hist": ColorHist,
    "embedding": Embedding,
    "sift_bovw": SiftBovw,
}


def build(name: str, params: dict):
    try:
        return METHODS[name](**params)
    except KeyError:
        raise ValueError(f"unknown method {name}; known: {', '.join(METHODS)}") from None
