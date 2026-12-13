# Curls in motion

[Open the interactive portrait](https://vochsel.com/splats/curls-4d) and pause while
the character is speaking. Drag the camera to check whether the teeth, eyes and hair
stay in place. Turn on sound to hear the generated voice.

## What helped

The source is a synthetic talking portrait. [4DAnyone](https://arxiv.org/abs/2608.20335)
generated two rings of 12 synchronized videos from it. We kept the decoded RGB values
lossless through training. The fitted performance covers 121 samples at 18 fps.
A time slice determines the position, conditional covariance and opacity of each Gaussian.
The viewer sorts the moving points by depth and evaluates degree-three spherical
harmonics at the camera direction.

| Experiment | What we saw |
| --- | --- |
| 100,000 steps | Good motion, blurry eyes and teeth from free camera positions. |
| 200,000 steps | Same 448,641 points. Some profiles sharpened, but the eyes still broke up in free orbit. Keep as a comparison. |
| Three-camera refinement | Strongest score on the lower ring. The face lost coherence when moving up to eye level. |
| **Six-camera refinement on 100k** | **Selected.** Another 484,000 Gaussians were initialized at rendered depth and optimized for 7,560 steps. Both rings constrain the face. |
| Tracked eye samples | Triangulated facial landmarks across the six generated views. Additional 3D samples follow the eyelids, with appearance from four measured directions. They fade beyond the observed angles. |

The eye samples enter the same depth sort as the rest of the scene. The selected
version uses no projection of the original talking video onto the face. That older
experiment caused a visible skin-tone seam. The gallery MP4 supplies synchronized
speech and a preview while the 3D streams load.

### Reconstruction checks

The [scorer](score_surface.py) measures mean absolute luma error on a 0–255 scale
for cameras 00, 01 and 11 across all 121 frames. The last column compares changes
in luma after aligning consecutive frames with optical flow. Lower is better.
These are **training views**. The scores measure detail recovered from the generated
views. They cannot establish skin color accuracy, identity fidelity or realism
from an unseen camera.

| Fit | Face | Eyes | Mouth | Temporal difference |
| --- | ---: | ---: | ---: | ---: |
| 100k | 6.478 | 13.714 | 10.373 | 4.301 |
| Three cameras | 2.565 | 4.606 | 2.864 | 2.573 |
| Six cameras | 3.465 | 6.195 | 4.891 | 2.924 |

On upper camera 12 the six-camera refinement reduced face error from 6.06 to 2.50
and eye error from 12.10 to 4.23. These scores precede the tracked eye layer.
The extra views earned their place through the upper-ring and free-orbit checks.

### Delivery checks

The silhouette pass downweights points far from the initialization hull at their
peak time. A tighter mask damaged the chin and neck. In the viewer, a projected
size and anisotropy check reduces streaks and a coverage pass attenuates isolated
specks. A small color correction targets outliers around the dark hair.

The web export keeps 870,500 moving Gaussians, including 555,291 with directional
color, and 8,322 eye samples per time after removing transparent entries. Geometry,
lighting and eyes occupy 59.2 MB together. In 19 paired Chrome renders at
576 × 720, the compact version differed from the uncompressed one by an average
0.079 levels per RGB channel on a 0–255 scale. This is an export check only.

Freezing a smile and orbiting revealed speckling where the extra face points
were visible in profile. The player now fades those 484,000 points between
roughly 35° and 54° from the front. The 386,500 surviving base points keep
their directional appearance through the full orbit. This is a playback change.
The reconstruction scores above were measured before it.

The remaining weaknesses are drifting strands near the silhouette, neck specks,
some softened mouth shapes and weaker detail outside the frontal camera group.
The performance is a short reconstruction of one character. The camera path, crop
and tracked detail need reassessment for each new subject.

### Use and attribution

This is a noncommercial research demo. The playback files contain the rendered
scene and its synthetic media. Training checkpoints, body-model files, landmarks
and model caches stay outside version control. See the
[4DAnyone repository](https://github.com/ant-research/4DAnyone),
[component notices](https://github.com/ant-research/4DAnyone/blob/main/docs/THIRD_PARTY_NOTICES.md),
[weight licences](https://huggingface.co/AntResearch/4DAnyone/blob/main/LICENSE.md)
and [SMPL-X terms](https://smpl-x.is.tue.mpg.de/modellicense.html) before reuse.
