import numpy as np
import pytest

pytest.importorskip("open3d")

from sunnynui.threed.mesh import Scan, fit_floor, height, merge_vertices, remove_floor  # noqa: E402
from sunnynui.threed.patches import fit_classes, topview  # noqa: E402


def grid(n: int, y: float, size: float = 0.2, flip: bool = False):
    """Flat square of 2*n*n triangles at height ``y``; normals up, or down with ``flip``."""
    xs = np.linspace(-size / 2, size / 2, n + 1)
    xx, zz = np.meshgrid(xs, xs)
    v = np.stack([xx.ravel(), np.full(xx.size, y), zz.ravel()], axis=1)
    idx = np.arange(v.shape[0]).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    t = np.concatenate([np.stack([a, c, b], -1), np.stack([b, c, d], -1)]).reshape(-1, 3)
    return v, (t[:, ::-1] if flip else t)


def two_layers() -> Scan:
    """Downward-facing bottom cap at y = 0 and an upward 'cat' surface at y = 0.05."""
    vb, tb = grid(10, 0.0, flip=True)
    vt, tt = grid(20, 0.05, size=0.1)  # 5 mm spacing, below the 1 cm cluster gap
    v = np.vstack([vb, vt])
    t = np.vstack([tb, tt + len(vb)])
    colors = np.vstack([np.zeros_like(vb), np.ones_like(vt)])
    return Scan(v, t, colors)


def test_merge_vertices_joins_seams_and_averages_corner_colours():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    t = np.array([[0, 1, 2], [3, 5, 4]])
    corners = np.zeros((2, 3, 3))
    corners[1] = 1.0  # second triangle white, first black
    s = merge_vertices(v, t, corners)
    assert len(s.vertices) == 4
    shared = [i for i, p in enumerate(s.vertices) if p.tolist() in ([1, 0, 0], [0, 1, 0])]
    assert np.allclose(s.colors[shared], 0.5)


def test_floor_is_found_on_the_cap_and_cut_off():
    s = two_layers()
    plane = fit_floor(s)
    assert plane[1] > 0.99 and abs(plane[3]) < 1e-6
    assert np.allclose(height(s, plane)[s.colors[:, 0] == 1], 0.05)
    cat = remove_floor(s, plane, cut=0.01)
    assert np.all(cat.colors == 1) and len(cat.triangles) == 800


def test_topview_keeps_the_highest_point_and_fills_holes():
    v = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0.004], [0.004, 0, 0], [0.004, 0, 0.004]])
    val = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    img = topview(v, val, res=0.002)
    assert img[0, 0] == 2.0  # y = 1 is above y = 0 at the same pixel
    assert not np.isnan(img[1, 1])  # gap inside the outline is filled


def test_fit_classes_orders_classes_by_lightness():
    rng = np.random.default_rng(0)
    dark = rng.normal([20, 2, 5], 1, (100, 3))
    orange = rng.normal([45, 5, 15], 1, (100, 3))
    white = rng.normal([80, 0, 5], 1, (100, 3))
    predict, centres = fit_classes([np.vstack([dark, orange]), white], k=3, ab_weight=3.0)
    assert np.all(np.diff(centres[:, 0]) > 0)
    assert set(predict(dark)) == {0} and set(predict(orange)) == {1} and set(predict(white)) == {2}
