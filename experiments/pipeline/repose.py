"""Test: cameras estimated from the video (VGGT) instead of the Blender proxy cameras, same frames, v2 trainer.

    uv run pipeline/repose.py nora-vggt --scene nora [--every 2]

Reuses frames and cut-outs already on Modal (no fal spend). Scores go to out/<name>/metrics.json.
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
p.add_argument("--scene", required=True)
p.add_argument("--every", type=int, default=2, help="use every n-th frame (VGGT memory)")
a = p.parse_args()
out = Path("out") / a.name
(out / "eval").mkdir(parents=True, exist_ok=True)


def status(step, message, state="live"):
    (out / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message}))


try:
    with modal.enable_output(), ms.app.run():
        status("pose", "Modal A100: VGGT cameras from the video frames")
        n = ms.repose.remote(a.name, a.scene, a.every)
        status("train", f"Modal L40S: v2 trainer on {n} frames with estimated cameras")
        metrics = ms.train2.remote(a.name)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        for e in ms.vol.listdir(f"/{a.name}/gsplat2/eval"):
            with open(out / "eval" / Path(e.path).name, "wb") as f:
                for chunk in ms.vol.read_file(e.path):
                    f.write(chunk)
        ms.fetch_result(a.name)
        src = Path("out") / a.scene / "v2v.json"
        if src.exists():
            (out / "v2v.json").write_text(src.read_text())
except BaseException as e:
    status("train", f"Failed: {str(e)[-400:]}", state="error")
    raise
status("done", "Splat ready (VGGT cameras, v2 trainer)", state="done")
print(json.dumps(metrics["eval"][-1], indent=1))
