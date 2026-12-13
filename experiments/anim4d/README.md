# Motion lab

Run these from the repository root. The viewer reads local, ignored scene files through Vite. Use `pnpm --dir viewer dev --port 5197`. [Assessment and metrics](RESULTS.md).

| Page | Data | What you can check |
| --- | --- | --- |
| `/anyone.html?subject=curls` | Curls 4DGS export | Pause speech, drag around her and play from another angle. **View color** switches SH on and off. |
| `/curls.html` | Video, relative depth and foreground alpha | Source detail over a small angle. Single visible surface only. |
| `/anyone.html?frame=30&detail` | Released fashion model plus optional face samples | Toggle extra source detail. Remove `detail` to see native 4DGS. `&camera=22` locks the initial view to calibration 22. |
| `/play4d.html?run=wave-D1&frame=44` | Recovered canonical splats, motion and input video | Compare all six fits against the original frame. |

## Watch the finished example

[Interactive Curls](https://vochsel.com/splats/curls-4d) · [Portrait MP4](https://pub-70227b4b6ec941678ce6c123dfa917a6.r2.dev/splats/curls-4d-v1/portrait.mp4)

```sh
uv run experiments/anim4d/fetch_demo.py
pnpm --dir viewer dev --port 5197
```

Open [the cached example](http://localhost:5197/anyone.html?demo=curls) or choose **4D demo**
in the viewer. The fetcher verifies SHA-256 digests and leaves existing files intact. Only
this opt-in path reads the motion data. Use the main page for static splats.

Training is optional and incurs GPU charges. The commands below reproduce experiments with
specific camera rigs, subject names, volume paths and model caches. Use fresh destinations
for new inputs. The capture, packer and viewer tests run locally.

## Private research setup

[4DAnyone](https://github.com/ant-research/4DAnyone) includes separately licensed components. Review [notices](https://github.com/ant-research/4DAnyone/blob/main/docs/THIRD_PARTY_NOTICES.md) and [model terms](https://huggingface.co/AntResearch/4DAnyone/blob/main/LICENSE.md). Keep the individually licensed [SMPL-X](https://smpl-x.is.tue.mpg.de/) file on your private volume. `modal_360.py` expects the existing LHM++ cache path in `ASSET`. Point it at your own authorized neutral NPZ to use another cache. The check validates topology only. Do not commit model files or credentials.

```sh
repo=out/lab/review/4DAnyone
mkdir -p out/lab/review
git clone https://github.com/ant-research/4DAnyone.git "$repo"
git -C "$repo" checkout 9a3b3caa0ca48629ec6d269bba5b842ad83c3ed0
```

Use a Python environment with PyTorch and NumPy for `pack_anyone.py`. It uses the upstream CPU covariance reference. The Modal apps use the existing `humanorbit-models` and `splat-people` volumes. The fashion control also uses `splat-lab-cache`. Check workspace billing before each run. A preflight meter check cannot account for unreported usage or other running jobs.

The included [transport patch](4danyone-lossless.patch) changes the 4DAnyone video writer,
VAE export, frame reader and cache key to preserve the generated RGB samples. The
[upstream Apache licence](LICENSE-4DAnyone) applies to the upstream code in that patch.

## Curls speech and 4D reconstruction

The input here is a locked 1080 × 1920 talking portrait at 24 fps with synchronized audio. Reuse `out/lab/curls-speaks.mp4`. To generate a fresh clip, run [speak.mjs](speak.mjs) with Node, `ai@7.1.5`, `AI_GATEWAY_API_KEY` and `REFERENCE_URL` for an authorized HTTPS portrait PNG. This charges the gateway separately. The script takes an optional destination and refuses an existing video. Use a new remote namespace before changing the input or generation recipe.

```sh
M=experiments/anim4d/modal_360.py
uv run modal run "$M" --stage prepare
uv run modal run "$M" --stage generate
uv run modal run "$M" --stage contact
uv run modal run "$M" --stage reconstruct
uv run modal run "$M" --stage fetch
python experiments/anim4d/pack_anyone.py "$repo" out/lab/curls.npz --dest out/curls360
ffmpeg -n -i out/lab/curls-orbit.mp4 -i out/lab/curls-speaks.mp4 -map 0:v -map 1:a -c copy -shortest -movflags +faststart out/lab/curls-360.mp4
```

The target grid uses two rings of 12 at −6° and +18°. Inspect `out/lab/angles.png` before fitting. `generate` uses the Turbo adapter, SDPA and an 18 fps timeline. 121 frames cover about 6.72 seconds. The native fit has a 30k-step budget, saving every 2,500 steps, and starts perceptual loss at 22,500. Rerun `reconstruct` to resume the same recipe. `check` builds and imports its CUDA extensions. The player samples the Gaussian field against the source audio clock.

### Inspect speech and take an early checkpoint

For the local 121-frame test, `target` downloads camera zero as lossless RGB. `front` uses the same camera and time stamps for a fixed-view native render. These are training views. Use the source to check which expressions survived synthesis, then use the target to check the fit. Track relative gaps between the inner lips and lids. A missing face, pose shift or false detection can make these statistics unreliable. Watch the clips as well.

```sh
uv run modal run "$M" --stage target --camera 0
uv run modal run "$M" --stage front --camera 0
uv run --with mediapipe --with opencv-python-headless --with scipy python experiments/anim4d/track_anyone.py out/lab/{curls-speaks,target-00,fit-00}.mp4
uv run python experiments/anim4d/check_speech.py out/lab/{curls-speaks,target-00,fit-00}.npy
```

To compare optional Curls source detail, also run `--stage target --camera 1` and `--stage target --camera 11`. Track `out/lab/target-{01,11}.mp4` as above. After packing, run `uv run --with opencv-python-headless --with scipy python experiments/anim4d/face_anyone.py --curls`. Open `/anyone.html?subject=curls&detail`. The native model is unchanged. The optional layer uses the source camera colors and fades on rotation.

For the optional Curls silhouette cleanup, get the matching visual hull and pack with SciPy installed. `&raw` in the player bypasses the weights. The mask tolerance around the wrists is specific to this setup.

```sh
mkdir -p out/lab/visual-hull
uv run modal volume get splat-people /_anyone/curls-fit/initialization/ out/lab/visual-hull/
python experiments/anim4d/pack_anyone.py "$repo" out/lab/curls.npz --dest out/curls360 --hull out/lab/visual-hull/initialization
```

While training, `--stage preview` downloads the latest complete render archive once it has reached the volume. Pack `out/lab/curls-preview.npz` into a separate directory to avoid replacing a finished scene. [The cached loader](cached_batches.py) keeps the original 8-bit RGBA training tensors and follows the native sampler, including the partial last batch. It uses roughly 10.5 GB of GPU memory on this grid. For a larger input revert to the streaming loader. Run `python experiments/anim4d/test_cached_batches.py` for the CPU ordering check.

### Longer native fit

The paid command `uv run modal run --detach experiments/anim4d/modal_360.py --stage longer` reuses the original hull and all 24 generated cameras on one H100. It limits the call to 2 hours 45 minutes with zero retries. Training targets 100,000 steps with perceptual loss from 75,000. The trainer saves every 2,000 steps and resumes from `checkpoints/latest.pt` if present. Without it the fit starts over. Check the workspace budget before starting. A detached launch alone does not confirm completion.

Inspect `uv run modal volume ls splat-people /_anyone/curls-100k` for the audio render `curls-100k.mp4` and check the training log for the final step before comparing `checkpoints/latest.npz` against the 30k control. The run uses no face overlay.

### Video exports

There are three distinct outputs. Preserve the unmodified NPZ for renderer checks.

- `curls-360.mp4` is the native orbit from the fit, muxed with source audio. No browser filter and no source detail.
- [capture_curls.cjs](capture_curls.cjs) records the local WebGL turn at 864 × 1080. With the Vite server running, Chrome, FFmpeg and Playwright available to Node, run `node experiments/anim4d/capture_curls.cjs out/lab/curls-native-turn.mp4`. Use a different filename and add `--detail` to reproduce the rejected face layer on the same path. Its skin tone differs from the neck. This uses the optional hull weights if packed.
- [view_residual.py](view_residual.py) is a separate rendering experiment. It needs the generated images and masks in the training folder. It reconstructs the expected depth of each pixel from the conditional Gaussians and projects that position into up to four adjacent cameras. It samples the difference between the generated camera and the native render, suppressing invalid projections by depth, angle and mask. This can introduce doubled contours, ghosting, color shifts and changes of texture between cameras. A standalone render archive cannot provide these residuals.

```sh
# For the residual alone use --stage residual, which writes appearance.mp4.
# For the combined test first build matching hull weights and the tracked face.
uv run modal run "$M" --stage combined
ffmpeg -n -i out/lab/combined.mp4 -i out/lab/curls-speaks.mp4 -map 0:v -map 1:a -c copy -shortest -movflags +faststart out/lab/curls-textured.mp4
```

### Limited-angle comparison

```sh
uv run modal run experiments/anim4d/modal_portrait_video.py
(cd out/lab && ffmpeg -n -i curls-speaks.mp4 -i curls-geometry.mp4 \
  -filter_complex '[1:v]split=2[d][a];[d]crop=540:960:0:0[depth];[a]crop=540:960:540:0[alpha];[depth][alpha]vstack[g];[0:v][g]hstack[v]' \
  -map '[v]' -map 0:a -c:a copy -c:v libx264 -preset fast -crf 11 -movflags +faststart curls-4d.mp4)
```

## Released model and facial-detail experiment

```sh
base=https://huggingface.co/AntResearch/4DAnyone/resolve/d5f28611090fcbe7e9ac964b752c4d55cfcabfeb/data
curl -fL "$base/4dgs/examples/pexels-fashion.npz" -o out/lab/pexels-fashion.npz
echo 'e1872ddd93db3bc361af3e16d554e3f5576799cc2c56a4759db1582ad47c1846  out/lab/pexels-fashion.npz' | shasum -a 256 -c -
python experiments/anim4d/pack_anyone.py "$repo" out/lab/pexels-fashion.npz
uv run modal run experiments/anim4d/modal_anyone.py --stage baseline
uv run modal run experiments/anim4d/modal_anyone.py --stage tracks
ffmpeg -n -i "$base/source/pexels/10331522-uhd_2160_4096_25fps.mp4" -frames:v 121 -vf 'crop=1280:1344:440:64' -c:v libx264 -preset veryfast -crf 8 out/lab/upper.mp4
uv run --with mediapipe --with opencv-python-headless --with scipy python experiments/anim4d/track_anyone.py out/lab/upper.mp4 out/lab/gpu/tracks/cam*.npz
uv run --with mediapipe --with opencv-python-headless --with scipy python experiments/anim4d/face_anyone.py
```

The tracker uses the local MediaPipe `experiments/models/face_landmarker.task`. The crop, three cameras and surface offset in `face_anyone.py` are specific to this example. The optional facial layer fades as the viewer turns away. Do not use it for renderer parity.

## Recovery and checks

```sh
uv run experiments/anim4d/recover.py ../splat-people-sr
uv run --with av python experiments/anim4d/wave_check.py
```

For the transport check install PyTorch, PyAV, OpenCV, Pillow and NumPy. Keep the original checkout clean. Modal applies the patch during the image build.

```sh
mkdir -p out/lab/4d-test
cp -R "$repo/fdanyone" out/lab/4d-test/
(cd out/lab/4d-test && git apply ../../../experiments/anim4d/4danyone-lossless.patch)
PYTHONPATH=out/lab/4d-test python experiments/anim4d/test_anyone.py
python experiments/anim4d/codec_check.py out/lab/4d-test viewer/public/anim/{wave,talk}.mp4
```

### Continue a completed Curls fit

The paid command `uv run modal run --detach experiments/anim4d/modal_360.py --stage extend` waits up to 40 minutes on CPU for the 100k movie and training checkpoint. Launch once. It calls one GPU trainer with zero retries and a 2 hour 45 minute timeout. It writes `/_anyone/curls-200k/` on the same volume. The original 100k folder is preserved. After checking that the old app has stopped, use `--stage resume200` to resume directly from the child. It checks for both checkpoint files before allocating a GPU. Only the final step changes. The optimizer, sampler, RNG and resolved settings carry over, so splitting still stops at 50k and pruning at 100k. This tests refinement with a fixed point count. A fresh 200k schedule would produce different geometry.

For a downloaded NPZ, read its embedded step and pack into `out/curls360-<step>`, using the same hull as above. Open `/anyone.html?subject=curls&step=80000&face&frame=36&raw` for the unfiltered local 80k snapshot. Use `step=30000` for the original.

### Facial detail diagnostic

Run `uv run --with torch python experiments/anim4d/test_continuation.py` for CPU checks. Run `uv run --with torch python experiments/anim4d/face_supervision.py` with the local Curls camera tracks. To test the auxiliary term in a separate training experiment, precompute each camera's regions from its own tracked target and disagreement. Use camera-major indices from the sampler to gather one list per batch item. Use empty lists for untracked views. Pass the premultiplied image, matched camera target and foreground mask before random background composition to `edge_loss`. It compares adjacent luminance differences within eye and mouth crops and discounts inconsistent tracks. It has no access to the higher-resolution source. The weight is uncalibrated. Neither scheduled run uses it.

### Profile and refine Curls

Use the same pinned source, 80k archive, generated target clips and tracked landmarks as above. The motion predictor reads generated frames before any splat training. The CPU preparation makes 8 × 8 motion vectors from forward and backward dense flow, landmark-aligned source patches and crop weights. The supervised render and reference use the same frame clock. Neither motion vectors nor source texture is required at playback.

```sh
M=experiments/anim4d/modal_360.py
uv run --with opencv-python-headless --with scipy python experiments/anim4d/prepare_refine.py
uv run --with opencv-python-headless --with scipy python experiments/anim4d/predict_motion.py
uv run --with torch --with scipy python experiments/anim4d/test_refine.py
uv run --with torch --with scipy python experiments/anim4d/test_cached_batches.py
```

After checking workspace usage and available capacity, these two separate paid experiments use one GPU each. The speed benchmark reads the latest Curls 100k checkpoint. It times a full forward and backward pass on eight four-view batches, excluding the optimizer, topology changes, data preparation and checkpoint writes. The two faster subset modes change which views receive perceptual gradients. `--fused` on the `longer` or `extend` stage enables **only** fused SSIM, preserving full perceptual supervision. The original schedule remains the default.

```sh
uv run modal run "$M" --stage speed
uv run modal run --detach "$M" --stage refine
```

The refinement stage uploads `out/lab/curls-80000.npz` and `out/lab/refine-input.npz`. It allocates a new directory on the splat-people volume under `/_anyone/experiment-…`, with no parent writes. All three forks restart the optimizer on the same 80k render archive at reduced learning rates. Each gets 768 steps, with two adjacent front frames and two other view samples, shuffled together. Every sixth timestamp is withheld from these extra steps only.

- **A** uses full perceptual supervision and the original similarity loss on the new sampling plan. It keeps the 80k point count and angular mask fixed.
- **B** uses fused SSIM and VGG on two shuffled samples per batch. It adds confidence-weighted spatial gradients in the tracked views and a separate 2× focal-length crop. The latter uses only signed luminance differences from the higher-resolution source. Landmark alignment blends observed front locations with the three-camera triangulation. After 256 steps, it splits opacity over up to 4,096 extra points near high face and hair gradients. It permits up to 4,096 additional existing points to learn directional appearance by ranking gradient energy across all RGB channels and SH bands.
- **C** adds a temporal term to B. Predict each new frame by warping the previous one with block motion. Match the prediction residuals of the splats and generated targets. Downweight inconsistent motion and large target prediction errors. The trial does not apply video compression to any training target.

Use the printed experiment name for scoring. If the local command disconnected, download `view-0.mp4` and `view-1.mp4` into `out/lab/<run>-view-0.mp4` and `out/lab/<run>-view-1.mp4` from the volume. These are lossless side-by-side renders from the three reloaded compact NPZs. If training stopped partway, add `--reuse experiment-xxxxxxxxxx` to the refinement launch to copy completed arms into a new run and train only the missing ones. Only reuse runs with identical data, code and settings.

```sh
uv run --with opencv-python-headless --with scipy python experiments/anim4d/score_refine.py "$run"
for mode in control detail motion; do
  uv run modal volume get splat-people "/_anyone/$run/$mode.npz" "out/lab/$run-$mode.npz"
  uv run --with torch --with scipy python experiments/anim4d/pack_anyone.py out/lab/review/4DAnyone "out/lab/$run-$mode.npz" --dest "out/curls360-$mode"
done
```

Open `/anyone.html?subject=curls&trial=motion&face&frame=36` or use `trial=control` and `trial=detail`. The comparison MP4 includes the same audio on both camera passes. The prediction demo displays absolute luminance errors amplified 12×. The DCT count uses a uniform step of eight on prediction residuals. It excludes motion and bitstream overhead.

In the metrics JSON, error arrays follow A/B/C. Strength and prediction arrays include the target first. The front `smoothed_control` diagnostic varies the blend of A with a one-pixel sigma Gaussian blur in 2.5% increments. It picks the closest match to C's average eye gradient and reports temporal error at that setting. This helps flag lower errors caused by smoothing. The comparison video always uses unfiltered model renders. Remove the local comparison MP4 before rerunning if it needs to be regenerated.

### Native Curls face refinement from 100k

Each trial preserves the first 448,641 points from the 100k archive. New Gaussians have spatial and temporal extent, a pair of rotations in four dimensions, opacity and degree-three directional appearance. All references, including any interpolated ones, are used only during training. The resulting standalone NPZ works in the upstream renderer. There is no source video texture in the viewer.

Use the pinned 4DAnyone checkout, local 100k NPZ and corresponding camera files from the private setup. The shared Modal volume must contain the 100k render NPZ, training data and perceptual weights. The three lower cameras require lossless generated clips and MediaPipe tracks. Each upper clip is cropped losslessly for landmark detection. The top-left crop corner is part of calibration.

```sh
M=experiments/anim4d/modal_360.py
D=experiments/anim4d
uv run --with opencv-python-headless --with scipy python "$D/prepare_surface.py"
uv run --with torch --with opencv-python-headless --with scipy python "$D/between.py"
for c in 12 13 23; do
  file="out/lab/upper-orbit-$c"
  uv run modal volume get splat-people "/_anyone/curls24/videos/$c.mp4" "$file-original.mp4"
  ffmpeg -v error -n -i "$file-original.mp4" -vf crop=480:480:112:128 -c:v libx264rgb -crf 0 -preset ultrafast "$file.mp4"
  uv run --with mediapipe --with opencv-python-headless --with scipy python "$D/track_anyone.py" "$file.mp4"
done
uv run --with torch --with opencv-python-headless --with scipy python "$D/eye_level.py"
PYTHONPATH=out/lab/review/4DAnyone uv run --with torch --with scipy python "$D/test_surface.py"
```

Choose a stage. Each invocation runs **one paid GPU trial** on Modal with a ten-minute timeout, no automatic retries and a unique volume directory. The launch checks current workspace spend. The existing long trainer can continue independently.

| Stage | Steps | Input | Purpose |
| --- | ---: | --- | --- |
| `surface` | 3,600 | surface-input.npz | Sample at rendered depth. Learn from rest. |
| `moving` | 3,600 | surface-input.npz | Same samples, initialize velocity from three calibrated cameras. |
| `sequence` | 6,000 | surface-input.npz and between.npz | Use every time, denser eye and mouth samples and two estimated intermediate views. |
| `six` | 7,560 | six-input.npz, between.npz and eye-level.npz | Both camera rings and five interpolated views around eye level. |

```sh
uv run modal run --detach "$M" --stage six
```

The first two stages omit every sixth timestamp in all cameras for refinement. The parent has already seen every frame. Run the scorer without `--all-frames` for these checks. For the full fits include `--all-frames` and report these as reconstruction scores only. Pass the printed directory name as `run`. If a download was interrupted, use `modal volume get` to restore the corresponding files under `out/lab` with the directory name and a hyphen prepended to each filename. The scorer reads the lossless side-by-side videos before MP4 distribution encoding. It writes local comparison videos with macOS Helvetica and FFmpeg drawtext. It refuses to overwrite existing videos. Use `--score-only` to repeat measurements.

```sh
uv run --with opencv-python-headless --with scipy python "$D/score_surface.py" "$run" --all-frames
uv run --with torch --with scipy python "$D/pack_anyone.py" out/lab/review/4DAnyone \
  "out/lab/$run-surface-7560.npz" --parent out/lab/curls-100000.npz --dest out/curls360-six
node "$D/test_surface_viewer.cjs" six
```

For the three-camera sequence, use `surface-6000.npz` and `out/curls360-surface`. The viewer check needs a running Vite server on port 5197, Playwright on the Node module path and Chrome. It compares a crop with the standalone raw 100k render. The packer checks all parent parameter arrays before enabling the toggle.

Open `/anyone.html?subject=curls&trial=six&face&frame=38`. **Face refinement** switches the extra points off and on. **Face** moves the camera to eye level. **Face · camera 00** in the menu zooms from the lower orbit. Camera 12 is above the face. Append `&baseline` to start with the extra points off. Append `&clean` to attenuate long streaks, extreme projected outliers and offscreen splats. The default and the offline numbers leave this off.

### Optional tracked eye splats

After packing the six-camera fit, run the following with the six sets of landmarks and the videos from cameras 00, 01, 11 and 12. Use the cropped upper camera 12 file from the previous section. The capture command uses the same Chrome and Playwright setup as the viewer test.

```sh
uv run --with opencv-python-headless --with scipy python experiments/anim4d/eye_splats.py
node experiments/anim4d/capture_eyes.cjs
```

Open `/anyone.html?subject=curls&trial=six&face&frame=38&eyes`. **Tracked eyes** switches a separate 25 MiB sample stream on and off. Turning **Face refinement** off hides both additions. **View color** controls the directional appearance of both the learned model and the eye samples. The `&arc` path drives the fixed camera motion used by the capture. Omit it for free orbit.

For each frame we triangulate 478 face landmarks across the six generated views. The eye regions use dense samples over the corresponding triangles and four sets of generated colors. The player blends their appearance by viewing direction and depth-sorts the samples together with the native Gaussians. They fade at larger angles. These sampled 3D Gaussians are a playback experiment and are absent from the standalone 4D NPZ. The capture applies the same optional `&clean` filter to all three panels. The three-way video shows the parent, the six-camera fit alone, and the same fit with the additional samples.

## Export the selected portrait

The selected fit is the 100k parent with the six-camera face pass. The guide above
builds `out/curls360-six` and its tracked eyes. For the cleaned presentation copy, supply
the matching initialization hull, the same render NPZ and `run` from the six-camera step.

```sh
D=experiments/anim4d
uv run --with torch --with scipy python "$D/pack_anyone.py" "$repo" \
  "out/lab/$run-surface-7560.npz" --parent out/lab/curls-100000.npz \
  --hull out/lab/visual-hull/initialization --dest out/curls360-showcase
cp out/curls360-six/eyes.bin out/curls360-six/eyes.json out/curls360-showcase/
# Use an empty output directory. Keep the downloaded demo separate.
uv run python "$D/pack_web.py" out/curls360-showcase out/my-4d-export
```

With Chrome and FFmpeg installed, Playwright on Node's module path and the dev server
running, capture a 4:5 portrait with the original audio. The renderer evaluates the
4D field twice per source frame. It interpolates the tracked 3D samples between measurements.
Set `SAMPLES=1` to export at the native 18 fps or `VIEW=turn` for a complete revolution.
`VIEW=freeze` holds the smile at source frame 47 while the camera travels around
the subject for three seconds. Speech resumes at the same frame. The camera path
and speech break are specific to Curls. Keep the original audio in
`out/lab/curls-speaks.mp4` for a native capture. The script refuses to overwrite an existing video.

```sh
node experiments/anim4d/capture_showcase.cjs out/lab/curls-4d.mp4
uv run python experiments/anim4d/test_pack_web.py
node experiments/anim4d/test_demo.cjs
```

To render the same camera move with only the public demo files, use the commands
below. `WEB=1` loads the compact motion, SH and eye data and takes audio from
the portrait preview. Set `PORT` to the viewer port (default 5197).

```sh
uv run experiments/anim4d/fetch_demo.py
WEB=1 VIEW=freeze node experiments/anim4d/capture_showcase.cjs out/curls-orbit.mp4
```

The interactive files are a JSON manifest plus gzip streams named `motion.bin`,
`sh.bin` and optionally `eyes.bin`. Serve the binary files as
`application/octet-stream` without HTTP content encoding. The decoder handles the gzip
payload. The portrait player uses a synchronized `portrait.mp4` as its preview and clock.
The published `scene.v2.json` adds an optional `faceStart` index to the original
manifest, reusing all three streams. Local packs write this field to `scene.json`
when given a two-layer fit. Older manifests render without the angle-dependent fade.
All geometry is in the fitted coordinate system. Hair cleanup and camera framing
are tuned for the Curls performance. A new subject needs those settings reviewed.
