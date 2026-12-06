import numpy as np
from PIL import Image

from sunnynui.vision.detect import GREY, apply_crop

DET = {"found": 1, "x0": 0.25, "y0": 0.1, "x1": 0.75, "y1": 0.9, "mask": "m.png"}


def test_box_crop_adds_margin_and_stays_inside():
    out = apply_crop(np.zeros((100, 200, 3), np.uint8), DET, "box", margin=0.1)
    assert out.shape == (97, 120, 3)  # 0.2-0.8 of 200 wide, 0.02-0.98 of 100 high


def test_no_detection_returns_the_image_unchanged():
    img = np.ones((10, 10, 3), np.uint8)
    assert apply_crop(img, {"found": 0}, "mask") is img
    assert apply_crop(img, None, "box") is img


def test_mask_greys_out_background(tmp_path):
    mask = np.zeros((50, 50), np.uint8)
    mask[20:30, 20:30] = 255
    Image.fromarray(mask).save(tmp_path / "m.png")
    img = np.full((100, 100, 3), 255, np.uint8)  # mask is resized to the image
    det = {"found": 1, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0, "mask": "m.png"}
    out = apply_crop(img, det, "mask", margin=0.0, masks=tmp_path)
    assert tuple(out[50, 50]) == (255, 255, 255)  # cat pixel kept
    assert tuple(out[5, 5]) == GREY  # background replaced


def test_load_detections_keeps_boxes_numeric_next_to_a_miss(tmp_path):
    from sunnynui.vision.detect import load_detections

    csv = tmp_path / "detections.csv"
    csv.write_text(
        "path,found,cls,score,n_cats,mask,x0,y0,x1,y1\n"
        "a.jpg,1,cat,0.99,1,a.png,0.1,0.2,0.5,0.6\n"
        "b.jpg,0,,0.0,0,,,,,\n"
    )
    dets = load_detections(csv)
    assert dets["a.jpg"]["x1"] - dets["a.jpg"]["x0"] == 0.4
    assert dets["b.jpg"]["mask"] == "" and not dets["b.jpg"]["found"]
    out = apply_crop(np.zeros((10, 10, 3), np.uint8), dets["a.jpg"], "box", margin=0.0)
    assert out.shape[:2] == (4, 4)


def test_color_hist_ignores_the_grey_fill_with_mask_crop():
    from sunnynui.experiments.methods import ColorHist

    img = np.zeros((20, 20, 3), np.uint8)
    img[:10] = (200, 50, 50)
    img[10:] = GREY
    half = ColorHist(crop="mask").feature(img)
    full = ColorHist(crop="mask").feature(np.full((5, 5, 3), (200, 50, 50), np.uint8))
    assert np.allclose(half, full)


def test_background_mode_greys_out_the_cat_box_only():
    img = np.full((10, 20, 3), 200, np.uint8)
    det = {"found": 1, "x0": 0.25, "y0": 0.2, "x1": 0.5, "y1": 0.6}
    out = apply_crop(img, det, "background")
    assert out.shape == img.shape
    assert (out[3, 7] == GREY).all() and (out[0, 0] == 200).all()
