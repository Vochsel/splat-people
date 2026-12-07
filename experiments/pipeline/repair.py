"""Generative repair pass: render the trained splat, restore detail on the renders, retrain on them.

    uv run pipeline/repair.py nora                 # -> nora-r  (splat + held-out scores vs the original frames)
    uv run pipeline/repair.py nora --in-scale 1    # restore at 2x full size, scaled back for training (4x the fal cost)

  1. Modal  render the v2 splat of <name> from every camera, as one orbit video (+ alpha per frame)
  2. fal    SeedVR2 video restoration ($0.001 per megapixel-frame): detail comes back, and because every frame
            starts from the same 3D splat and is restored as a video, the frames agree with each other
  3. Modal  retrain on the repaired frames; held-out frames are still scored against the ORIGINAL recast frames
"""
import argparse
import json
import sys
from pathlib import Path

import fal_client

sys.path.insert(0, str(Path(__file__).parent))
import generate as gen  # noqa: E402
import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

SEEDVR = "fal-ai/seedvr/upscale/video"

p = argparse.ArgumentParser()
p.add_argument("name", help="run trained with the v2 trainer")
p.add_argument("--scene", help="run whose prepared scene it was trained on (default: itself)")
p.add_argument("--out", help="name of the repaired splat (default: <name>-r)")
p.add_argument("--factor", type=float, default=2.0, help="SeedVR2 upscale factor (it refuses 1x)")
p.add_argument("--in-scale", type=float, default=0.5,
               help="scale the renders by this before restoring. 0.5 with --factor 2 gives full-size output for "
                    "$0.001 x megapixels x frames (~$0.70); 1.0 restores at 2x full size for 4x the cost")
p.add_argument("--noise", type=float, default=0.05, help="SeedVR2 noise_scale: lower invents less")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--cap", type=int, default=1_000_000)
a = p.parse_args()
scene = a.scene or a.name
new = a.out or f"{a.name}-r"
out = Path("out") / new
(out / "eval").mkdir(parents=True, exist_ok=True)
gen.STATUS_DIR = out
renders, repaired = out / "renders.mp4", out / "repaired.mp4"


def pull(remote, dest):
    with open(dest, "wb") as f:
        for chunk in ms.vol.read_file(remote):
            f.write(chunk)


try:
    with modal.enable_output(), ms.app.run():
        if not renders.exists():
            gen.status("train", "Repair 1/3: rendering the splat from every camera (Modal)")
            ms.render2.remote(a.name, scene)
            pull(f"/{a.name}/repair/renders.mp4", renders)
        if not repaired.exists():
            gen.status("recast", f"Repair 2/3: SeedVR2 video restoration x{a.factor:g} (fal)")
            src = renders
            if a.in_scale != 1.0:  # the soft renders hold about half-resolution detail anyway
                import subprocess
                src = out / "renders_small.mp4"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(renders), "-vf",
                                f"scale=trunc(iw*{a.in_scale}/2)*2:trunc(ih*{a.in_scale}/2)*2:flags=lanczos",
                                "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(src)], check=True)
            r = gen.call(SEEDVR, {"video_url": fal_client.upload_file(src), "upscale_mode": "factor",
                                  "upscale_factor": a.factor, "noise_scale": a.noise, "seed": 0,
                                  "output_quality": "maximum"})
            gen.download(r["video"]["url"], repaired)
        with ms.vol.batch_upload(force=True) as b:
            b.put_file(repaired, f"/{a.name}/repair/repaired.mp4")
        gen.status("train", "Repair 3/3: retraining on the repaired frames (Modal, ~6 min)")
        metrics = ms.train2.remote(new, scene, a.steps, a.cap, "", 0.1, a.name)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        for e in ms.vol.listdir(f"/{new}/gsplat2/eval"):
            pull(e.path, out / "eval" / Path(e.path).name)
        ms.fetch_result(new)
        src = Path("out") / scene / "v2v.json"
        if src.exists():
            (out / "v2v.json").write_text(src.read_text())
except BaseException as e:
    gen.status("train", f"Failed: {str(e)[-400:]}", state="error")
    raise
gen.status("done", "Splat ready (v2 trainer + repair pass)", state="done")
print(json.dumps(metrics["eval"][-1], indent=1))
