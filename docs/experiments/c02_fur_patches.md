# c02 — Fur patches on the 3D body

| | |
|---|---|
| Track | c (3D) |
| Status | done (one scan per cat) |
| Config | `configs/c02_fur_patches.yaml` |
| Code | `src/sunnynui/threed/mesh.py` (load, floor), `src/sunnynui/threed/patches.py` (colours, classes, top view) |
| Data | c01 scans → `data/derived/3d/<cat>/patches.npz` (gitignored) |
| W&B | group `c02`, run `c02-fur-patches-ab_weight3.00-k3-radius0.01-voxel5.00e-03` (class shares) |
| Report | `c_3d_rekonstruktion.tex`, "Fellflecken im 3D-Modell"; figure `img/private/c02_patches.png` |

## Goal
Turn the textured scans into a map of fur-patch classes per cat. This is the basis for 2D templates
(c03) and matching against camera frames (c04/c05). Question: do the two cats differ in *where* and
*how much* of each colour they show?

## Setup
1. **Load:** the colour of every texture corner is read at its UV coordinates. Vertices duplicated
   along texture seams are merged, and their colours averaged.
2. **Cut off the floor.** The scans are closed hulls with a flat bottom cap. The floor plane is
   RANSAC-fitted to the downward-facing triangles and has to be horizontal (normal·y ≥ 0.97; a tilted
   fit, e.g. through Nui's belly, is discarded and refitted). Everything lower than `floor_cut` above
   it is dropped, then the largest spatial cluster is kept (DBSCAN, 1 cm gap). `floor_cut` is set per
   cat from the height histogram of upward-facing triangles: Nui lies on a cushion with its surface
   about 7 cm above the cap, so `0.09`; Sunny lies on the floor, so `0.015`.
   - Plain RANSAC on all vertices failed: the largest plane is the cat's back or flank.
   - Mesh connectivity does not remove scraps of the surroundings, because they share slivers of
     triangles with the cat. A spatial gap does.
3. **Smooth the colours.** Single texels show hair strands and shadow. Lab colours are averaged per
   5 mm voxel, then over neighbouring voxels within 1 cm.
4. **Classes:** joint k-means over both cats in Lab, with a and b weighted ×3 relative to L.
   - Without the weighting, and without smoothing, k-means only splits by lightness.
   - With k = 4, the dark class splits along the lighting gradient across Nui's body, so k = 3.
5. **Top view:** rasterised from above (y up) at 2 mm per pixel, with the highest vertex per pixel.
   Gaps inside the outline are filled from the nearest pixel.

Runs locally on the CPU in about 1 minute.

## Results
| Class | L | a | b |
|---|---|---|---|
| dark | 27.5 | 1.9 | 5.3 |
| orange | 45.0 | 4.3 | 13.1 |
| white | 74.9 | 0.3 | 6.6 |

| Cat | Vertices (without floor) | dark | orange | white |
|---|---|---|---|---|
| Nui | 153,679 | 83.4 % | 11.8 % | 4.8 % |
| Sunny | 132,298 | 65.0 % | 25.3 % | 9.7 % |

The figure (private, `docs/report/img/private/c02_patches.png`) shows the patterns:
- **Sunny:** large orange areas on the flank and back, white legs and paws, a white spot in the middle
  of the back.
- **Nui:** mostly dark (dilute, grey-brown), small orange flecks on head and shoulders, white on the
  head.

## Conclusion
- The fur-patch layouts differ clearly between the cats: Sunny has twice as much orange and white as
  Nui, in large connected patches.
- **Caveat:** these are the shares of the *visible surface in one pose* (one scan per cat). They are
  not body constants. A curled-up cat hides its belly and legs.
- **Open contradiction with a01:** on masked photos the colour histogram was at chance (b03), although
  the 3D shares differ (12 % vs 25 % orange). Possible reasons:
  - Lighting and white balance vary between photos.
  - a01 uses only 8 coarse hue bins without smoothing, so single hairs and shadows dominate.
  - The visible share changes with pose.

  A cheap test: classify the pixels of masked photos with the c02 class centres and use the
  orange/white share as a 2-number feature.
- Next: c03, render top-down templates from the patch map in typical Luma poses.
