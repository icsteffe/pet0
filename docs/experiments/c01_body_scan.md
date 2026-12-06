# c01 — Body scan of both cats

| | |
|---|---|
| Track | c (3D) |
| Status | done (one scan per cat) |
| Config | none (data acquisition) |
| Data | `data/raw/3d/{nui,sunny}_2026-12-06/` (gitignored; zips kept next to them) |
| W&B | none |
| Report | `c_3d_rekonstruktion.tex`, "Aufnahme" |

## Goal
Get a textured 3D model of each cat's body. Face scans had failed earlier, because awake cats move
and sleeping cats hide their faces. The fur-patch layout on the back and sides is what the Luma
camera sees from above.

## Setup
- Capture: each cat loafing on its favourite spot. Multiple photos taken in a circle around the cat
  with the RealityScan app. The head moved now and then, but the body stayed still, which is enough for
  photogrammetry. A connected model needed **3–4 attempts per cat**.
- Reconstruction: RealityScan / RealityCapture engine (named in the `.mtl` header), exported as OBJ + MTL + 4096² diffuse
  texture + normal map, one zip per cat (2026-12-06).
- Inspection with Open3D 0.19 (new uv group `3d`: `uv sync --group 3d`).

## Results
| Cat | Vertices | Triangles | Extent x × y × z (m) | Texture |
|---|---|---|---|---|
| Nui | 206,963 | 342,806 | 0.47 × 0.32 × 0.68 | 4096 × 4096, diffuse + normal |
| Sunny | 157,822 | 267,406 | 0.35 × 0.13 × 0.35 | 4096 × 4096, diffuse + normal |

- y is up. The top view (x–z) matches the Luma camera's viewpoint.
- Both cats are lying down (Sunny curled up). The fur patches are clearly visible on the textured
  surface.
- The meshes are **closed hulls**: after merging seam vertices every edge belongs to exactly two
  triangles. RealityScan caps the underside with a flat bottom (26–32 % of the surface faces down).
  Open3D still reports "not watertight" (self-intersections), which does not matter here.
- Open3D reports hundreds of "connected components" (821 / 463). These come from the texture seams:
  vertices are duplicated per UV island. After merging (`merge_close_vertices(1e-6)`) each scan is
  **one** connected surface (Nui 171,403 vertices, Sunny 133,703).
- Floor and cushion remnants are therefore attached to the cat and have to be cut off geometrically
  (c02), not dropped as small components. Nui lies on a cushion about 7 cm thick.

## Conclusion
- Scanning the body works where face scans failed. The quality is good enough for c02 (fur patches in
  3D) and c03 (rendered top-down templates).
- Both cats lie in a different pose, so a direct 3D-to-3D comparison is not meaningful. The patch map
  has to be pose-independent, or be compared in 2D (c04/c05).
- Next: [c02](c02_fur_patches.md), cutting off the floor and clustering the fur colours into patch classes.
