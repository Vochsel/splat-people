"""Retrain an existing scene with the v2 trainer (no fal spend: reuses frames, cut-outs and cameras on Modal).

    uv run pipeline/retrain.py maya-v2 --scene maya-dense
    uv run pipeline/retrain.py maya-v2-noalign --scene maya-dense --rounds ""    # ablation

Held-out scores go to out/<name>/metrics.json, side-by-sides (render | frame) to out/<name>/eval/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--scene", required=True, help="run whose prepared scene to train on")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--cap", type=int, default=1_000_000)
p.add_argument("--rounds", default="",
               help="alignment rounds 'steps:cap,...' before the final training; '' = no alignment")
p.add_argument("--lpips", type=float, default=0.1)
p.add_argument("--no-fetch", action="store_true", help="smoke test: do not add the splat to the viewer")
a = p.parse_args()

out = Path("out") / a.name
(out / "eval").mkdir(parents=True, exist_ok=True)


def status(step, message, state="live"):
    (out / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))


try:
    with modal.enable_output(), ms.app.run():
        status("train", f"Modal L40S: v2 trainer, {a.steps} steps, cap {a.cap:,}, alignment rounds [{a.rounds}]")
        metrics = ms.train2.remote(a.name, a.scene, a.steps, a.cap, a.rounds, a.lpips)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        for e in ms.vol.listdir(f"/{a.name}/gsplat2/eval"):
            with open(out / "eval" / Path(e.path).name, "wb") as f:
                for chunk in ms.vol.read_file(e.path):
                    f.write(chunk)
        if not a.no_fetch:
            ms.fetch_result(a.name)
            src = Path("out") / a.scene / "v2v.json"
            if src.exists():
                (out / "v2v.json").write_text(src.read_text())
except BaseException as e:
    status("train", f"Failed: {str(e)[-400:]}", state="error")
    raise
status("done", "Splat ready (v2 trainer)", state="done")
print(json.dumps(metrics["eval"][-1], indent=1))
