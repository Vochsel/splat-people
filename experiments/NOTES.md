# Lab notes

Written as the work happened (November 2026), newest at the bottom. Run names refer to `out/` folders and
Modal volume paths that aren't in this repo. "The user" is me (Ben); most of this was written by Claude.

## Run history (all for the "blonde" subject)

| out/ dir | what | result |
|---|---|---|
| `blonde` | first run, older AI-orbit + VGGT route | `viewer/public/splats/blonde.ply` |
| `blonde-tt`, `blonde-tt-cam` | turntable recast of the proxy, then exact Blender cameras | splats in viewer |
| `blonde-hq` | high quality: 1080P recast, body + head orbits, depth loss, 30k steps | splat in viewer (19:54) |
| `blonde-head` | head close-up experiments | splat in viewer |
| `blonde-hq2` | hq rerun; `fin.py` re-ran `finish` from the `hq2.pt` checkpoint | splat in viewer |
| `blonde-g` | **latest**: "guided" head. GPT Image paints a grid of 8 proxy views, which is projected onto the proxy before the recast (`grid.py`, then `recast.py`) | killed in Modal prep at 22:20; restarted and **finished 22:59** → `viewer/public/splats/blonde-g.ply` |

## Gotchas
- Launch long Modal runs with `nohup` (or `modal run --detach`). Otherwise closing the terminal stops the app.
- Keep fal/Modal spend low. Check contact sheets before paying for recast or training steps.

## 2026-11-09 evening: fixes after blonde-g
Problems seen: the painted proxy (`--guide head`) baked the proxy's smears into the recast; the eyes opened partway through
the orbit; a hard line between the head and body passes; the face lighting differed between the start and end frames.
Changes (high quality default now):
- **One combo shot** (`render_turntable.py --focus combo`): head orbit (144 frames), 48-frame dolly out, body orbit (144) = 336 frames = 14 s,
  inside Recast's 15 s single-shot limit. One recast means one identity and one lighting, with no head/body seam or colour match.
  `--split` brings back the old two-pass route.
- Orbits **start at the back of the head** (`--start 180`), so the loop's start/end join lands on hair, not the face.
- **`--flat`** proxy lighting (key light at 25%, brighter world) plus a `STEADY_LIGHT` prompt.
- **Stronger `FROZEN` prompt**: eyes stay open the same amount, and the face is identical whenever it turns back into view.
- **gsplat `--app_opt`**: a per-image appearance embedding absorbs lighting drift. It's baked to SH0 colours in the PLY.
- The image `STYLE` now asks for a calm neutral expression with the mouth closed and the eyes open (easier to hold than a smile).
- Guide painting is off by default.
- Other video-to-video options on fal (researched 2026-11-09): Kling O3 Pro v2v edit ($0.168/s, ≤15 s), Kling v4 v2v edit (≤30 s,
  $0.141/s at 1080p, billed on input + output). None of them has a structure-strength or face-lock control. Recast is still the best fit.
- New subject **maya** (South Asian woman, low bun, rust knit top) is the first run with all of the above.

## 2026-11-11: trainer v2 (`pipeline/train_splat.py`, run with `pipeline/retrain.py`)
Reuses a prepared scene on the Modal volume (no fal spend): `uv run pipeline/retrain.py maya-v2 --scene maya-dense`.
Holds out every 8th frame and scores the person only; writes `out/<name>/metrics.json` and `out/<name>/eval/*.jpg`
(render | frame). MCMC growth, full SH, LPIPS loss, per-frame affine colour, optional alignment rounds (`--rounds`).

Measured on maya (held-out frames, 42 of 333):

| run | PSNR | LPIPS | sharpness vs frame |
|---|---|---|---|
| 10k steps, 1M cap, no alignment (**default**, `maya-v2`, 5.8 min) | 23.4 | 0.218 | 0.32 |
| 30k steps, 1.5M cap, no alignment | 19.9 | 0.256 | 0.29 |
| 10k/1M round + alignment, then 30k/1.5M | 20.1 | 0.253 | 0.30 |

- **Per-frame flow alignment does not help.** With a forward/backward-checked flow the frames slide only ~0.8 px on
  average (p95 1.8 px) against the splat. The frames disagree in content (detail, shading), not in position.
- **Longer training and more Gaussians overfit**: held-out scores drop and floaters appear around the arms and waist.
- Sharpness stalls at about a third of the source frame in every configuration, so the limit is the input frames'
  mutual consistency, not the trainer.
- Aligning mid-training is useless: MCMC renders are noisy until the learning rate has decayed.
- The crop's opacity cut-off (0.018) threw away 77% of an MCMC splat; v2 results use 0.005 (`recrop2`).
- Outputs of the two 30k runs are in `out/_ablation/`. Modal GPU used for all of this: about 95 L40S-minutes.

## 2026-11-11 (later): nora, repair pass, camera test
- **nora** (frizzy hair, satin dress, hand on hip): Recast does not hold posed limbs where the proxy has them, and the eyes
  follow the camera. Baseline held-out PSNR 19.9 / LPIPS 0.283 / sharpness 0.26; ghost arm and leg in the viewer.
- Eye masks alone (`nora-eyes`) gave rainbow eyes (unconstrained SH). `nora-v3` = eye masks + SH degree 0 +
  proxy-silhouette mismatch masks (`eyes.py`, trainer `--sh-degree 0 --band`): no rainbow or ghost leg, still soft,
  eye smeared in profile, PSNR 19.3. User verdict: not good enough.
- Repair pass (`pipeline/repair.py`, SeedVR2 video on fal, ~$0.70; needs 0.5x input because it refuses 1x): on maya,
  sharpness 0.32 -> 0.69 but LPIPS 0.218 -> 0.235. Not run on nora.
- Kling v4 edit is misaligned because it redraws the person (bigger head, narrower body) instead of tracing the proxy.
- **Cameras from the video (VGGT feed-forward, `pipeline/repose.py`) are worse than the Blender cameras**:
  nora 16.5 PSNR (vs 19.9), maya Kling v4 10.8 (collapsed). VGGT kept zero points at its default confidence on cut-outs.
- VoxelKei (splat-human.vk.land): method not public; he says frames are cut from a generated video, splats are SH degree 0,
  174k-884k splats, full body and fingers are hard. Candidate to test next: HumanOrbit (Wan 2.1 LoRA, 360 orbit of a person).

## 2026-11-11 (evening): new route = HumanOrbit orbit + its own cameras
Recast-on-proxy is retired as the default: it does not hold posed limbs. HumanOrbit (github.com/otiek/HumanOrbit, Wan 2.1 I2V
480P + orbit LoRA, no licence file; VGGT-1B is non-commercial) makes an 81-frame 360 orbit from ONE image, and its
VGGT + bundle-adjustment script gives cameras. Views agree: no ghost limbs on nora.

Files: `pipeline/modal_orbit.py` (orbit, cameras, optional SeedVR2 upscale; models on volume `humanorbit-models`),
`pipeline/from_orbit.py` (scene + parallel cut-outs + v2 trainer), `pipeline/orbit_make.py` (one command, untested).

    uv run modal run pipeline/modal_orbit.py::test --names <n> [--area 921600] [--no-fast] [--keep-bg]
    uv run pipeline/from_orbit.py <n> [--src <orbit>] [--anchor 0.3] [--up 2] [--sh-degree 2]

Held-out scores (nora; frames differ in resolution, so compare within a row group only):

| run | frames | PSNR | LPIPS | sharpness |
|---|---|---|---|---|
| nora (Recast, proxy cameras) | 1080x1920 | 19.9 | 0.283 | 0.26 |
| ho2-nora (480p, lossless) | 544x736 | 26.1 | 0.062 | 0.46 |
| ho2-nora-hi (720p: `--area 921600`) | 848x1120 | 24.0 | 0.087 | 0.40 |
| ho2-nora-hi-a (720p + front anchor) | 848x1120 | 24.1 | 0.089 | 0.54 |

Findings:
- HumanOrbit saves frames as JPEG quality 75: patched to also write lossless PNGs (`images_png`), used downstream.
- 720p works (same ~2.5 min in fast mode on A100-80GB) and is the biggest quality gain so far. Not yet tried larger.
- Full sampler (`--no-fast`, 50 steps, cfg 5, 14.6 min): more natural hair, but invents more on the back. Not a clear win.
- SeedVR2 2x (self-hosted, `::upres`, 2.7 min): scores worse than native; added detail disagrees between views. Kept as an option.
- Front anchor (`--anchor`): original image at full res on frame 0's camera, as a second pass with depth locked to the
  orbit-only surface and splats kept thin along the view ray. Without the lock, eyes sank and embroidery sat at the wrong depth.
  At 480p it still smears 30-45 degrees off axis; at 720p it holds much better.
- Soft hair edges on the grey backdrop (`--soft-edges`) left a grey halo: off. Only for a backdrop colour not on the person.
- Too many splats for the frame size gives needles: cap = 1.5 x W x H, plus a penalty on long thin splats.
- HumanOrbit's hard cut-out leaves a rim of the old backdrop on hair. Plan: generate the front image on a flat colour
  (generate.py BACKDROPS) and pass it with `--keep-bg`. Blocked: fal balance exhausted (2026-11-11).
- Two from_orbit.py runs at the same time were cancelled by Modal twice ("local client disconnected"); run one at a time.
- Lighting looks flatter than Recast (HumanOrbit was trained on rendered scans). View-dependent colour is off by default.

## 2026-11-11 (night)
- **Best splat so far, by the user's eye: `ho2-nora-up`** = HumanOrbit 720p orbit of a head-and-upper-body CROP of the front image
  (top 40%), trained on its own. Sharpest face, curls and embroidery. Cost: views agree less (slide ~2 px, PSNR 21.8,
  LPIPS 0.199) and the arm ghosts. Not yet aligned to the full-body orbit.
- Larger than 720p is worse: 1088x1440 orbits score lower on both subjects (slide 1.6 px on blonde). 720p is the sweet spot.
- Front anchor judged not worth it by the user: off by default.
- Runs no longer need the laptop: `uv run pipeline/remote.py start <name> --front img [--area --up 1.5 --sh-degree --robust 8 --src]`,
  then `uv run pipeline/remote.py sync [--watch]`. `start` redeploys both Modal apps. Each orbit job now works in a private folder
  (two jobs sharing the volume folder used to overwrite each other's subject).
- Key-pose editors at 1136x1504 (`pipeline/modal_upscale.py`, results in `out/_keyup/`): Qwen-Image-Edit-2511 adds real detail and
  keeps identity; its drift is a ~2% zoom/shift, 0.7-2.6 px after re-fitting; 2.9 min per image on A100. FLUX.2 klein 4B is fast
  but turned the head in the back view. Whether the detail agrees between neighbouring views is untested.
- Viewer: PLYs are slimmed (zero SH coefficients dropped, ~4x smaller) by `pipeline/slim_ply.py`, automatically on download.
  Runs page loads a splat only on click. `--robust` (ghost removal) added to the trainer, first test `ho2-nora-up-r`.

## 2026-11-12: overlapping close-up orbits merged (`pipeline/train_tiles.py`, `remote.py merge`)
Three HumanOrbit 720p orbits of overlapping crops of the front image (top 0-40%, 30-70%, 60-100%) plus a full-body 720p
orbit as the common world. `out/<name>/tiles.json` = {base, source [w,h], tiles [{name, box}]}; every run in it must have
finished (`remote.py start`), then `uv run pipeline/remote.py merge <name>`.
- Alignment works: frame 0 of each orbit is a known crop of the same photo -> 3D-3D pairs via each splat's depth ->
  similarity, then refinement against renders of the base splat. Residual 0.3-0.4% of scene size (1.1% on nora's legs tile).
- **Composite mode (default) is the one that works**: no retraining. Each tile's own splat is moved into the base world and
  its opacity follows a height ramp, o -> 1-(1-o)^w, so neighbours cross-fade. maya-t: upper region LPIPS 0.061;
  nora-t: PSNR 24.4, LPIPS 0.097, 1.6M splats. Results `maya-t`, `nora-t` in the viewer.
- Retrain mode (one new splat on all tiles' frames) came out blurry three times (sharpness 0.11 vs 0.33 for the tile alone);
  cause not found. Not the step sizes; not the starting set (which had been 2,598 points because of a 0.3 opacity filter:
  these MCMC splats are made of faint splats, almost none above 0.3).
- Known defects: each tile invents its own unseen sides (maya's legs tile adds a white trouser stripe); nora shows a doubled
  skirt hem at the mid/low seam and the elbow ghost from the upper tile; maya's mid tile (black trousers) is mottled.
- `remote.py sync` right after `merge`/`start` can pick up the PREVIOUS run's "done" status: wait a minute first.
- 720p full sampler (`ho2-nora-hi-full`) scored slightly worse than fast mode (LPIPS 0.114 vs 0.087): not worth 6x the time.
- `--robust` ghost removal made the arm worse (ignored regions fill with smears): off, noted in the code.


## 2026-12-07: where the ghost limbs came from, and the neck merge

**Ghost limbs.** The three-crop merge (`walt`, `nora-t`, ...) contains only the close-up splats, not the full-body
one. The middle crop starts below the shoulders, so HumanOrbit sees arms with no shoulders to hang from; in
walt-mid's raw orbit the hands swing out from the body around the back and come back at the end. A splat takes
every position as real: doubled, smeared arms. The full-body orbit keeps the arms still. Held-out scores agree:
the middle crop is the worst orbit on both men (walt-mid PSNR 18.4 / LPIPS 0.283 vs walt-body 23.6 / 0.142).

**Neck merge (now the default).** Full-body splat below the collar, head close-up above, cross-faded over ~80
photo rows (`span` in the merge spec). Single arms at every angle and the close-up's face detail. Two orbits per
person instead of four. walt-n, theo-n, nora-n, maya-n.

**Refine: re-render and sharpen (did not work; code in experiments/refine/).** Render the full-body splat from its
own cameras plus zoomed head views, sharpen with SeedVR2 (self-hosted, 7B, 2x), retrain at 2x. What went wrong, in
the order it was found:

- Close virtual head cameras (0.7 m from the face) let the trainer fake the face with blobs near those cameras:
  streaks off the chest and a doubled face from the side. Proof: with plain renders and no SeedVR2 at all, held-out
  PSNR was 19-21 on data that agrees perfectly. Fix: head views from the orbit cameras' own positions with a longer
  lens (every head ray is also a body ray) -> 31-34.
- Thin needle Gaussians, never seen up close in training, show as lines in zoomed renders; SeedVR2 sharpens them
  into hair-like scratches on skin and cloth. The 3B model and 1.5x do the same. Fix: dilate each Gaussian to its
  body-frame footprint in the head renders (gsplat eps2d, antialiased mode).
- SeedVR2 invents a different fabric weave in every body view -> a grid on the trousers. Fix: plain renders for
  the body, sharpen only the head.
- Even with all three fixed (walt-rG), the result is softer than the original and has murky translucent patches up
  close: a splat refit to renders of another splat loses detail, and SeedVR2 cannot add a face the full-body orbit
  never resolved. walt-rA (sharpened body views only) is clean of streaks but has the SeedVR2 weave.
