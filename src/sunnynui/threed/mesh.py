"""Load a textured photogrammetry scan and cut off the floor (experiments c01/c02).

The scans (RealityScan, OBJ + diffuse texture, y up, metres) are closed hulls: the app caps the
underside with a flat bottom, and a thin strip of floor or cushion stays attached around the cat.
The floor plane is fitted to the downward-facing triangles (the cap), constrained to be roughly
horizontal; everything lower than ``FLOOR_CUT`` above it is removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCANS = Path("data/raw/3d")
FLOOR_CUT = 0.015  # metres kept clear above the floor plane
MIN_UPRIGHT = 0.97  # |cos| between plane normal and +y for a plane to count as floor


@dataclass
class Scan:
    """A scan as plain arrays: merged vertices, triangles, per-vertex RGB in [0, 1]."""

    vertices: np.ndarray  # (n, 3) float
    triangles: np.ndarray  # (m, 3) int
    colors: np.ndarray  # (n, 3) float

    def to_open3d(self):
        import open3d as o3d

        m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(self.vertices), o3d.utility.Vector3iVector(self.triangles)
        )
        m.vertex_colors = o3d.utility.Vector3dVector(self.colors)
        return m

    def triangle_normals(self) -> np.ndarray:
        p = self.vertices[self.triangles]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def subset(self, keep: np.ndarray) -> Scan:
        """Keep the vertices in the boolean mask ``keep`` and the triangles fully inside it."""
        tri = self.triangles[keep[self.triangles].all(axis=1)]
        new = np.full(len(keep), -1)
        new[keep] = np.arange(keep.sum())
        return Scan(self.vertices[keep], new[tri], self.colors[keep])


def find_obj(cat: str, root: Path = SCANS) -> Path:
    """Newest scan folder of a cat, e.g. ``data/raw/3d/nui_2026-12-06/Nui.obj``."""
    dirs = sorted(d for d in root.glob(f"{cat}_*") if d.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no scan folder {root}/{cat}_*")
    objs = list(dirs[-1].glob("*.obj"))
    if len(objs) != 1:
        raise FileNotFoundError(f"expected one .obj in {dirs[-1]}, found {len(objs)}")
    return objs[0]


def merge_vertices(
    vertices: np.ndarray, triangles: np.ndarray, corner_colors: np.ndarray, tol: float = 1e-6
):
    """Merge vertices duplicated along texture seams; average the colours of all corners.

    Returns ``Scan``. ``corner_colors`` has one RGB per triangle corner, shape (m, 3, 3).
    """
    key = np.round(vertices / tol).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    tri = inverse[triangles]
    n = len(first)
    acc = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(acc, tri.ravel(), corner_colors.reshape(-1, 3))
    np.add.at(cnt, tri.ravel(), 1)
    colors = acc / np.maximum(cnt, 1)[:, None]
    good = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    return Scan(vertices[first], tri[good], colors)


def load_scan(obj: Path) -> Scan:
    """Read OBJ + diffuse texture; colour each vertex from the texture at its UVs."""
    import open3d as o3d
    from PIL import Image

    m = o3d.io.read_triangle_mesh(str(obj), False)
    v, t = np.asarray(m.vertices), np.asarray(m.triangles)
    uv = np.asarray(m.triangle_uvs).reshape(-1, 3, 2)
    if len(uv) != len(t):
        raise ValueError(f"{obj}: no texture coordinates")
    tex_files = sorted(obj.parent.glob("*diffuse*")) or sorted(obj.parent.glob("*.jpg"))
    tex = np.asarray(Image.open(tex_files[0]).convert("RGB"), dtype=np.float64) / 255
    h, w = tex.shape[:2]
    col = np.clip((uv[..., 0] * w).astype(int), 0, w - 1)
    row = np.clip(((1 - uv[..., 1]) * h).astype(int), 0, h - 1)
    return merge_vertices(v, t, tex[row, col])


def fit_floor(scan: Scan, seed: int = 0, tries: int = 5) -> np.ndarray:
    """Plane ``(a, b, c, d)`` with unit normal pointing up (+y), fitted to the bottom cap."""
    import open3d as o3d

    normals = scan.triangle_normals()
    pts = scan.vertices[scan.triangles[normals[:, 1] < -0.8]].mean(axis=1)
    o3d.utility.random.seed(seed)
    for _ in range(tries):
        if len(pts) < 50:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        plane, inliers = pc.segment_plane(0.005, 3, 5000)
        plane = np.asarray(plane)
        plane = plane / np.linalg.norm(plane[:3])
        if plane[1] < 0:
            plane = -plane
        if plane[1] >= MIN_UPRIGHT:
            return plane
        pts = np.delete(pts, inliers, axis=0)  # a tilted surface (belly, cushion): try again
    raise RuntimeError("no horizontal floor plane found in the bottom cap")


def height(scan: Scan, plane: np.ndarray) -> np.ndarray:
    return scan.vertices @ plane[:3] + plane[3]


def remove_floor(scan: Scan, plane: np.ndarray, cut: float = FLOOR_CUT) -> Scan:
    """Drop everything up to ``cut`` above the floor, then keep the biggest spatial cluster."""
    above = scan.subset(height(scan, plane) > cut)
    return largest_cluster(above)


def largest_cluster(scan: Scan, eps: float = 0.01) -> Scan:
    """Keep the biggest group of vertices with gaps < ``eps`` (m) between them.

    Spatial rather than mesh connectivity: scraps of the surroundings can still share a sliver of
    triangles with the cat, but they are separated from it by a visible gap.
    """
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan.vertices))
    labels = np.asarray(pc.cluster_dbscan(eps=eps, min_points=5))
    sizes = np.bincount(labels[labels >= 0])
    return scan.subset(labels == sizes.argmax())
