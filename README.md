# splat-people

One image of a person in, a 3D Gaussian splat you can orbit out.

```
prompt ──image model──▶ front.png ──HumanOrbit──▶ 360° orbit + cameras ──gsplat──▶ person.ply
```

The write-up, with interactive results and everything that didn't work:
[Splatting humans](https://vochsel.com/blog/splatting-humans).

## How it works

A splat needs lots of photos of the same thing from known angles. For someone who doesn't exist, a video model
makes them up. The catch is that it makes up a slightly different person every frame, and the splat can only be
as sharp as those frames agree with each other.

[HumanOrbit](https://github.com/otiek/HumanOrbit), a Wan 2.1 LoRA, does a full 360° orbit around a person who
holds still, and its VGGT + bundle adjustment step gives the cameras. That turned out to be the thing that
matters. The main route:

1. **Front image.** GPT Image 2.6 through [Vercel AI Gateway](https://vercel.com/docs/ai-gateway) or
   [fal](https://fal.ai) (any image model either one serves), or your own full-body photo.
2. **Orbits.** HumanOrbit at 720p on a Modal A100, two in parallel: one of the whole body, and one of a close-up
   crop of the top 40% of the photo, so the face gets the video model's full resolution. ~2.5 min each once the
   model is loaded.
3. **Splats.** BiRefNet cut-outs, then a gsplat MCMC trainer with an LPIPS loss and per-frame colour correction
   on a Modal L40S (~6 min each, in parallel). Every 8th frame is held out and scored.
4. **Merge.** Frame 0 of the close-up orbit is a known crop of the same photo, so its splat can be aligned to the
   full-body one (3D-3D pairs from depth, then refined against renders). Below the collar the result is the
   full-body splat; above it, the head close-up; they cross-fade over a short band at the neck. No retraining.

Why not close-ups of the whole body? An earlier version split the photo into three overlapping crops (top,
middle, bottom). Where a crop cuts through the arms, HumanOrbit has nothing to pin the arm pose to and lets the
arms drift during the orbit, and the splat bakes every position in: ghost limbs. The full-body orbit holds them
still. `--collar` moves the hand-over row if the automatic guess (15% of the way down the person) is off.

You get `viewer/public/splats/<name>.ply` (merged) and `<name>-body.ply` (the full-body orbit alone).

## Setup

You need [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account, and pnpm for the viewer.

```bash
uv sync
cp .env.example .env            # AI_GATEWAY_API_KEY or FAL_KEY (or neither, if you bring your own photo)
uv run modal setup              # if Modal isn't logged in yet
uv run modal run pipeline/modal_orbit.py::fetch_models    # once: Wan 2.1 I2V 14B + LoRAs to a Modal volume (~70 GB)
cd viewer && pnpm install && cd ..
```

## Make a person

```bash
uv run pipeline/make.py theo "photo of a 34 year old man, short curly black hair, olive chore jacket, dark jeans" --images-only
# look at out/theo/front.png, then
uv run pipeline/make.py theo
uv run pipeline/sync.py theo --watch        # the Modal job runs on its own; sync whenever

cd viewer && pnpm dev                       # / to orbit splats, /runs.html for progress
```

Or do it all from a web page: a webcam shot, an uploaded photo, or a prompt in, live progress from Modal, and the
splat in 3D at the end.

```bash
uv run pipeline/server.py                   # http://localhost:8765  (--no-deploy if the Modal apps are current)
```

From a webcam shot or a headshot, an edit model draws the person full body first; you check that image before
any GPU time is spent. Runs land in `out/<name>/` like any other, and the Modal job keeps going if you stop the server.

To make a finished splat bendy: `rig.py` puts a 20-bone skeleton in it (body keypoints found on a front render of the
splat itself, capsule skin weights, plus a soft belly bone), and `/web/rig.html` plays it with jiggle physics you can grab
and shake with the mouse. It skins in Spark (linear blend, covariance splats) and squashes/stretches the soft bones
with their volume kept. "record demo" writes a 1080x1350 MP4 of a scripted drag, cursor drawn in.

```bash
uv run pipeline/rig.py ben                  # viewer/public/splats/ben.rig.json + ben.skin.bin, CPU, ~20 s
# then http://localhost:8765/web/rig.html?name=ben
```

Other options:

```bash
uv run pipeline/make.py alex --front my_photo.png            # your own photo: full body, feet in frame, plain backdrop
uv run pipeline/make.py alex "..." --backend fal              # pick the image backend
uv run pipeline/make.py alex "..." --model bfl/flux-2-pro     # any image model the backend serves
uv run pipeline/make.py alex "..." --pose "he stands with his hands in his pockets"
uv run pipeline/make.py alex --single                         # one orbit, no head close-up: faster, softer face
uv run pipeline/make.py alex --ref me.jpg --headshot           # head and shoulders only: one orbit of a portrait
uv run pipeline/make.py alex --collar 300                     # where the head hands over to the body (photo row)
```

The input matters. HumanOrbit was trained on rendered scans, so a calm, evenly lit, full-body shot on a plain
backdrop works best. The default prompt suffix asks for exactly that.

Cost: a few cents for the image, and roughly 4 A100-minutes + 5 L40S-minutes of Modal GPU per orbit (plus model
loading), so a dollar or two per person.

## Portrait detail

Default degree-zero HumanOrbit runs now refine the finished splat against the original
image and the generated training views. This applies to both portraits and full bodies,
after merging any head close-up. The refinement adds surface samples, fits colour and
opacity, then adjusts visible positions to better match the source. It adds a GPU pass
and increases the PLY size. Each subject still needs only one input image.

Use `--no-face-detail` for the original route. Deploy the updated Modal app before
using `--no-deploy`. For an existing human run with the original files and cameras
still on the volume, run the following to update its local PLY and JSON.

```bash
uv run modal run pipeline/modal_splat.py::portrait --name alex
```

The remote original is preserved. Normal runs fall back to it if refinement fails.
Check `portraitDetail` in the exported JSON. The two `sourcePSNR` values compare
the original and refined outputs over the same high-confidence foreground pixels.
These numbers measure the fitted input, not unseen angles. Base training metrics
remain in `metrics.json`. Regenerate any existing rig because splat indices change.

## Turntable videos

With the viewer running (`cd viewer && pnpm dev`), open
`http://localhost:5173/turntable.html?name=<name>&seconds=8&push=1`. It renders one full turn frame by frame (so every
frame is clean, however heavy the splat) and saves transparent PNGs to `out/_turntable/<name>/`. `push=1` dollies in
to the face over the second half. Keep the tab in front: browsers throttle background tabs. Then:

```bash
ffmpeg -framerate 30 -i out/_turntable/<name>/%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p <name>.mp4
```

## Optional 4D motion

[Play Curls in the gallery](https://vochsel.com/splats/curls-4d) or try the same scene locally.
Scrub to a blink, then drag to orbit that instant. Use **Tracked eyes** and **View color** to compare.
The demo downloads about 66 MB once and runs in WebGL 2. It needs no Modal account.

```bash
uv run experiments/anim4d/fetch_demo.py
pnpm --dir viewer dev --port 5197
# http://localhost:5197/anyone.html?demo=curls
```

The main workflow still makes a static splat from an image. Motion has its own
[viewer and training instructions](experiments/anim4d/README.md). The experiment starts
from a talking video, generates 24 views with [4DAnyone](https://arxiv.org/abs/2608.20335),
then fits time-varying Gaussians. See the [comparison](experiments/anim4d/RESULTS.md) for
the six-view face pass, tracked eyes, limitations, and model terms.

## Cleaning up a result

Drag the `.ply` into [SuperSplat](https://superspl.at/editor) to delete leftover floaters, then export a compressed
`.spz` or `.sog` for the web. `pipeline/slim_ply.py` already drops unused colour coefficients (about 4x smaller).

## Layout

```
pipeline/
  make.py          front image, crops, starts the Modal job
  server.py        local web page: webcam/upload/prompt in, live Modal progress, 3D view (web/index.html)
  rig.py           bones and skin weights for a finished splat (web/rig.html plays it with jiggle physics)
  sync.py          pulls progress and results
  images.py        image backends: Vercel AI Gateway, fal
  modal_orbit.py   HumanOrbit on Modal (orbit + cameras)
  modal_splat.py   cut-outs, training, merge, the end-to-end `person` job
  train_splat.py   the trainer (runs on Modal)
  train_tiles.py   aligns the head close-up to the full body and cross-fades them (runs on Modal)
  slim_ply.py      smaller PLYs for the viewer
viewer/            three.js + Spark viewer and a live runs page
experiments/       optional anim4d/ motion lab, earlier routes and NOTES.md
```

## Known issues

- The splat can only be as sharp as HumanOrbit's frames agree with each other. Clothing texture is softer than the
  photo, and the backs of people are invented and a bit mottled.
- Ghosting around the head is reduced, not gone: the head close-up and the full-body orbit are separate
  generations and don't fully agree on the head's shape, so some angles show a halo or a doubled edge.
- HumanOrbit's hard cut-out leaves a thin rim of grey backdrop in hair, and some teal fringing on arm edges.
- Lighting comes out flatter than the source photo.

## Licences

This repo's code is MIT. The models it downloads are not all permissive:

- **HumanOrbit** has no licence file at the time of writing. Treat it as research-only until it does.
- Its camera step uses **VGGT-1B**, whose weights are non-commercial. `facebook/VGGT-1B-Commercial` exists.
- Wan 2.1 is Apache-2.0. BiRefNet is MIT. gsplat is Apache-2.0.

So: fine for experiments, check before you ship anything with it.
