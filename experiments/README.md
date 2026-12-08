# Experiments

Everything that was tried on the way to the main route, kept as it was when it was retired. `NOTES.md` is the
lab notebook: what each run did and how it scored. The blog post
[Splatting humans](https://vochsel.com/blog/splatting-humans) tells the story.

These scripts are self-contained in `experiments/pipeline/` (they import each other, not the main
`pipeline/`). Run them from the repo root so `out/` and `viewer/public/splats/` resolve the same way, and install
the extra dependencies first: `uv sync --extra experiments`. Some steps also need Blender on your PATH and a
`FAL_KEY`.

They are not maintained. Expect rough edges.

## Route 1: AI orbit videos + VGGT poses

Front image -> back view (GPT Image) -> two half-orbit videos (Kling O3) -> VGGT guesses the cameras -> gsplat.
Video models will not keep a person still for a whole orbit, so the splat blurs.

```bash
uv run experiments/pipeline/generate.py alice "photo of a 30 year old woman, ..."
uv run modal run experiments/pipeline/modal_splat.py --name alice
```

## Route 2: 3D proxy + exact cameras + video restyle

Front/back image -> Rodin 3D proxy -> Blender renders an exact camera orbit -> MiniMax H3 Recast restyles it
photoreal -> gsplat with the Blender cameras (no pose estimation). Includes painted head guides, a combined
head/body shot, MediaPipe blink filtering, depth loss against the proxy, eye masks and a SeedVR2 repair pass.
Works on an A-pose. Falls apart on posed limbs: Recast does not keep them where the proxy has them.

```bash
uv run experiments/pipeline/make.py alice "photo of a 30 year old Japanese woman, ..."   # ~$9 per person on fal
```

| file | what |
|---|---|
| `make.py` | route 2, one command |
| `proxy_cams.py`, `render_turntable.py` | Blender orbit renders and exact COLMAP cameras from the proxy |
| `guide.py` | paint the proxy head from a GPT Image grid before the recast |
| `face.py`, `eyes.py` | MediaPipe expression check (drop blinks), eye masks |
| `repair.py`, `v2v_alt.py` | SeedVR2 repair pass, other video-to-video models |
| `repose.py` | cameras from the video (VGGT) instead of the proxy: worse |
| `retrain.py`, `refinish.py` | retrain or re-export from a prepared scene |
| `modal_splat.py` | the full Modal app, all routes (the main route uses a trimmed copy) |

## Route 3 variations (HumanOrbit)

The main route is HumanOrbit at 720p with three close-up orbits merged in. These variations were tried and
dropped:

- `--anchor`: a second training pass on the original front image at full resolution. Sharper straight on,
  smears off axis at 480p, and the improvement wasn't worth the extra splats at 720p.
- SeedVR2 upscale of the orbit (`modal_orbit.py::upres`): the upscaler invents detail per frame, so it scores worse.
- Larger than 720p frames, the full 50-step sampler, `--robust` ghost removal, retraining one splat on all close-ups:
  all worse, see `NOTES.md`.
- `modal_upscale.py`: Qwen-Image-Edit / FLUX.2 key-pose upscales. Never fed back into a splat.
- `orbit_make.py`, `from_orbit.py`, `remote.py`: earlier drivers for the HumanOrbit route.
