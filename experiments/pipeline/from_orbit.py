"""Splat from a HumanOrbit result (pipeline/modal_orbit.py): its frames + its cameras, v2 trainer.

    uv run pipeline/from_orbit.py ho-maya                          # frames as generated (544x736)
    uv run pipeline/from_orbit.py ho-maya-x2 --src ho-maya --up 2  # SeedVR2-upscaled frames (modal_orbit.py::upres)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import generate as gen  # noqa: E402
import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--src", help="HumanOrbit result name (default: same as name)")
p.add_argument("--up", type=int, default=1, help="use the frames upscaled by this factor (run modal_orbit.py first)")
p.add_argument("--anchor", type=float, default=0.0,
               help="share of training steps on the original front image at full resolution, e.g. 0.2")
p.add_argument("--soft-edges", action="store_true", help="train the hair fringe against the raw frame, not the matte")
p.add_argument("--sh-degree", type=int, default=0,
               help="view-dependent colour: 0 = one colour per splat, 1-3 = highlights and sheen may change with angle")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--cap", type=int, default=1_000_000)
a = p.parse_args()
src = a.src or a.name
out = Path("out") / a.name
(out / "eval").mkdir(parents=True, exist_ok=True)
gen.STATUS_DIR = out
label = "HumanOrbit (Wan 2.1 orbit LoRA)" + (f" + SeedVR2 {a.up}x" if a.up > 1 else "")
(out / "v2v.json").write_text(json.dumps({"model": "HumanOrbit", "label": label}))
if (Path("out") / src / "front.png").exists() and not (out / "front.png").exists():
    (out / "front.png").write_bytes((Path("out") / src / "front.png").read_bytes())

try:
    with modal.enable_output(), ms.app.run():
        gen.status("prep", "Modal: frames + cut-outs + HumanOrbit cameras")
        names = ms.scene_from_orbit.remote(a.name, src, a.up)
        if a.up > 1:
            with open(out / f"orbit_x{a.up}.mp4", "wb") as f:
                for chunk in ms.vol.read_file(f"/{a.name}/orbit_x{a.up}.mp4"):
                    f.write(chunk)
        chunks = [names[i:i + 6] for i in range(0, len(names), 6)]  # ~14 containers side by side
        list(ms.cutout_png.map([a.name] * len(chunks), chunks))
        n = len(names)
        gen.status("train", f"Modal L40S: v2 trainer on {n} frames")
        metrics = ms.train2.remote(a.name, "", a.steps, a.cap, "", 0.1, "", a.soft_edges, a.anchor, a.sh_degree)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        for e in ms.vol.listdir(f"/{a.name}/gsplat2/eval"):
            with open(out / "eval" / Path(e.path).name, "wb") as f:
                for chunk in ms.vol.read_file(e.path):
                    f.write(chunk)
        ms.fetch_result(a.name)
except BaseException as e:
    gen.status("train", f"Failed: {str(e)[-400:]}", state="error")
    raise
gen.status("done", "Splat ready (HumanOrbit frames, v2 trainer)", state="done")
print(json.dumps(metrics["eval"][-1], indent=1))
