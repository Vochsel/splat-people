"""New route, one command: prompt -> front image on a flat colour backdrop -> HumanOrbit 360 orbit + cameras
-> splat (v2 trainer, original image pinned at full resolution on the front camera).

    uv run pipeline/orbit_make.py zoe "photo of a 28 year old woman, ..." --pose "she stands with ..." --images-only
    uv run pipeline/orbit_make.py zoe                      # continue once the front image looks right
    uv run pipeline/orbit_make.py zoe --front my.png       # or bring your own image (on a flat backdrop)

  1. fal    GPT Image: front.png on a flat backdrop (--backdrop blue|green|magenta: a colour not on the person)
  2. Modal  HumanOrbit (A100): the backdrop is kept, no cut-out; 81 lossless frames + bundle-adjusted cameras
  3. Modal  cut-outs in parallel, then the v2 trainer with the front anchor   -> viewer/public/splats/<name>.ply
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import generate as gen  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("prompt", nargs="?")
p.add_argument("--front", type=Path)
p.add_argument("--pose")
p.add_argument("--backdrop", choices=gen.BACKDROPS, default="blue")
p.add_argument("--images-only", action="store_true", help="stop after the front image")
p.add_argument("--full", action="store_true", help="HumanOrbit full sampler (~15 min) instead of the 4-step fast mode")
p.add_argument("--anchor", type=float, default=0.0, help="front-image detail pass (off: judged not worth it)")
a = p.parse_args()
out = Path("out") / a.name
out.mkdir(parents=True, exist_ok=True)
gen.STATUS_DIR = out
front = out / "front.png"
if a.front:
    shutil.copy(a.front, front)
elif not front.exists():
    if not a.prompt:
        p.error("give a prompt or --front")
    im = gen.IMAGE_MODELS["gpt"]
    gen.status("front", f"Generating front image on a {a.backdrop} backdrop")
    r = gen.call(im["t2i"], {"prompt": f"{a.prompt}. {gen.style(a.pose or gen.A_POSE, a.backdrop)}", **im["t2i_args"]})
    gen.download(r["images"][0]["url"], front)
if a.images_only:
    gen.status("front", "Front image ready. Check it, then rerun without --images-only", state="idle")
    sys.exit()

here = Path(__file__).parent
gen.status("recast", "Modal A100: HumanOrbit 360 orbit + cameras")
subprocess.run(["uv", "run", "modal", "volume", "put", "-f", "splat-people", str(front), f"/_humanorbit_in/{a.name}.png"], check=True)
subprocess.run(["uv", "run", "modal", "run", str(here / "modal_orbit.py") + "::test", "--names", a.name, "--keep-bg",
                *(["--no-fast"] if a.full else [])], check=True)
with open(out / "orbit.mp4", "wb") as f:
    import modal_splat as ms
    for chunk in ms.vol.read_file(f"/_humanorbit/{a.name}/orbit/results_original.mp4"):
        f.write(chunk)
subprocess.run(["uv", "run", str(here / "from_orbit.py"), a.name, "--anchor", str(a.anchor)], check=True)
