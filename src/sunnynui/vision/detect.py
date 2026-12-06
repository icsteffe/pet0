"""Find the cat in every photo once, so methods can drop the background (experiment b03).

    uv run python -m scripts.compute --pull data/derived/detections -- \
        uv run python -m sunnynui.vision.detect

Mask R-CNN (torchvision, COCO weights) runs on each photo of a splits file. The best
detection of class "cat" (or "dog" if no cat is found: look-alike pets get confused)
is stored in ``data/derived/detections/detections.csv`` with a box in relative
coordinates [0, 1], and its mask as ``masks/<sha1>.png``. Photos without a detection
above ``MIN_SCORE`` get an empty row and are used uncropped (``found == 0``).

The images are EXIF-rotated and scaled to ``DETECT_SIDE`` first; relative boxes and
masks are resized to whatever size a method loads, see ``apply_crop``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sunnynui.data.dataset import SPLITS, load_splits

OUT = Path("data/derived/detections")
DETECTIONS = OUT / "detections.csv"
CLASSES = {17: "cat", 18: "dog"}  # COCO category ids in torchvision's list
MIN_SCORE = 0.5
DETECT_SIDE = 1024
GREY = (124, 116, 104)  # ImageNet mean: neutral for the backbones


def detect_all(paths: list[str], out: Path = OUT) -> pd.DataFrame:
    import torch
    from PIL import Image, ImageOps
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_V2_Weights,
        maskrcnn_resnet50_fpn_v2,
    )
    from torchvision.transforms.functional import to_tensor

    from sunnynui.utils import userenv

    device = userenv.device()
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    model.eval().to(device)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    sha = load_splits().set_index("path")["sha1"].to_dict() if SPLITS.exists() else {}
    rows = []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((DETECT_SIDE, DETECT_SIDE))
        with torch.inference_mode():
            pred = model([to_tensor(img).to(device)])[0]
        labels, scores = pred["labels"].cpu().numpy(), pred["scores"].cpu().numpy()
        row = {"path": path, "found": 0, "cls": "", "score": 0.0, "n_cats": 0}
        row["n_cats"] = int(((labels == 17) & (scores >= MIN_SCORE)).sum())
        for cls in CLASSES:  # cat first, dog only as fallback
            hit = np.nonzero((labels == cls) & (scores >= MIN_SCORE))[0]
            if len(hit):
                k = hit[np.argmax(scores[hit])]
                x0, y0, x1, y1 = pred["boxes"][k].cpu().numpy()
                mask = (pred["masks"][k, 0].cpu().numpy() >= 0.5).astype(np.uint8) * 255
                # Luma frames are all called thumbnail.jpg: fall back to a hash of the path
                key = sha.get(path) or hashlib.sha1(path.encode()).hexdigest()
                name = f"{key}.png"
                Image.fromarray(mask).save(out / "masks" / name)
                w, h = img.size
                row.update(
                    found=1,
                    cls=CLASSES[cls],
                    score=float(scores[k]),
                    mask=name,
                    x0=x0 / w,
                    y0=y0 / h,
                    x1=x1 / w,
                    y1=y1 / h,
                )
                break
        rows.append(row)
        if i % 25 == 0 or i == len(paths):
            print(f"{i}/{len(paths)} detected", flush=True)
    df = pd.DataFrame(rows)
    # Merge with earlier runs (other splits files), so detecting Luma frames keeps the photo rows.
    file = out / "detections.csv"
    if file.exists():
        old = pd.read_csv(file)
        df = pd.concat([old[~old["path"].isin(df["path"])], df], ignore_index=True)
    df.to_csv(file, index=False)
    return df


def load_detections(path: Path = DETECTIONS) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m sunnynui.vision.detect")
    df = pd.read_csv(path)  # boxes stay numeric; photos without a cat have NaN there
    df["cls"] = df["cls"].fillna("")
    df["mask"] = df["mask"].fillna("")
    return {r["path"]: r for r in df.to_dict("records")}


def apply_crop(
    rgb: np.ndarray, det: dict | None, mode: str, margin: float = 0.1, masks: Path = OUT / "masks"
) -> np.ndarray:
    """``box``: cut to the cat's box (+margin); ``mask``: also grey out non-cat pixels;
    ``background``: control experiment, the full frame with the cat's box greyed out.

    Without a detection the image comes back unchanged.
    """
    if mode == "none" or not det or not det.get("found"):
        return rgb
    from PIL import Image

    h, w = rgb.shape[:2]
    out = rgb
    if mode == "background":  # control: everything *except* the cat (its whole box greyed out)
        out = rgb.copy()
        bx0, by0 = int(det["x0"] * w), int(det["y0"] * h)
        out[by0 : int(det["y1"] * h) + 1, bx0 : int(det["x1"] * w) + 1] = GREY
        return out
    if mode == "mask":
        m = Image.open(masks / det["mask"]).resize((w, h), Image.NEAREST)
        keep = np.asarray(m) >= 128
        out = np.where(keep[..., None], rgb, np.array(GREY, dtype=rgb.dtype))
    elif mode != "box":
        raise ValueError(f"unknown crop mode {mode}")
    bw, bh = det["x1"] - det["x0"], det["y1"] - det["y0"]
    x0 = int(max(0.0, det["x0"] - margin * bw) * w)
    y0 = int(max(0.0, det["y0"] - margin * bh) * h)
    x1 = int(min(1.0, det["x1"] + margin * bw) * w)
    y1 = int(min(1.0, det["y1"] + margin * bh) * h)
    return np.ascontiguousarray(out[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--splits", type=Path, default=SPLITS)
    args = ap.parse_args(argv)
    df = detect_all(load_splits(args.splits)["path"].tolist())
    print(
        f"found a cat/dog in {int(df['found'].sum())}/{len(df)} photos "
        f"({(df['cls'] == 'dog').sum()} as dog); "
        f"two or more cats in {int((df['n_cats'] >= 2).sum())}"
    )
    print(f"-> {DETECTIONS}")


if __name__ == "__main__":
    main()
