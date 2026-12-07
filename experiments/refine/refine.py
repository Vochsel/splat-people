"""Sharpen a finished splat without generating anything new: render it, restore the renders, retrain.

    uv run experiments/refine/refine.py alex-body              # -> alex-body-r
    uv run experiments/refine/refine.py alex --out alex-sharp  # a --single run works too
    uv run pipeline/sync.py alex-body-r --watch

  1. Modal L40S  render the splat from its own 81 orbit cameras, plus 81 virtual cameras circling the head
  2. Modal A100  SeedVR2 restores both render videos at 2x (each as one video, so detail stays steady)
  3. Modal L40S  a new splat trained on the restored views, at 2x the orbit's resolution

Why renders and not more generated close-ups: renders of one splat agree with each other by construction, and a
virtual head camera needs no crop of the photo, so there is no cut-off arm for a video model to re-imagine
(cropped HumanOrbit close-ups move the arms during the orbit, which is where the ghost limbs came from).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "pipeline"))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run", help="a finished single-orbit run, e.g. alex-body")
p.add_argument("--out", help="name of the refined splat (default: <run>-r)")
p.add_argument("--factor", type=float, default=2, help="restoration upscale (training resolution vs the orbit)")
p.add_argument("--head-frac", type=float, default=0.30, help="share of the body height the head views frame")
p.add_argument("--no-deploy", action="store_true")
a = p.parse_args()

import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

new = a.out or f"{a.run}-r"
out = ROOT / "out" / new
out.mkdir(parents=True, exist_ok=True)
if not a.no_deploy:
    print("deploying modal_refine.py")
    subprocess.run(["uv", "run", "modal", "deploy", str(Path(__file__).parent / "modal_refine.py")], check=True,
                   stdout=subprocess.DEVNULL)
for f in ("metrics.json", "status.json"):
    (out / f).unlink(missing_ok=True)
(out / "status.json").write_text(json.dumps({"step": "train", "state": "live", "message": "Started on Modal"}))
with ms.vol.batch_upload(force=True) as b:
    b.put_file(out / "status.json", f"/{new}/status.json")
src_front = ROOT / "out" / a.run.removesuffix("-body") / "front.png"
if src_front.exists():
    (out / "front.png").write_bytes(src_front.read_bytes())
call = modal.Function.from_name("splat-people-refine", "refine").spawn(a.run, new, a.factor, a.head_frac)
(out / "run.json").write_text(json.dumps({"call": call.object_id, "spec": None, "refine_of": a.run}, indent=1))
print(f"started refine {a.run} -> {new} on Modal ({call.object_id})\n  uv run pipeline/sync.py {new} --watch")
