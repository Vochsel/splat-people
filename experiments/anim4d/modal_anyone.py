"""Budgeted 4DAnyone renderer. Uses the pinned released NPZ with no pose fitting."""
import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
LAB = ROOT / "out/lab"
sys.path.insert(0, str(ROOT / "pipeline"))
import modal_splat as ms  # noqa: E402

app = modal.App("splat-people-anyone")
image = (ms.train_image.add_local_python_source("modal_splat")
         .add_local_dir(LAB / "review/4DAnyone/fdanyone", "/root/fdanyone", ignore=["**/__pycache__/**"])
         .add_local_file(LAB / "pexels-fashion.npz", "/root/fashion.npz")
         .add_local_file(Path(__file__).with_name("anyone_gpu.py"), "/root/anyone_gpu.py"))
cache = modal.Volume.from_name("splat-lab-cache")


@app.function(image=image, gpu="L40S", timeout=900, max_containers=1, retries=0, volumes={"/cache": cache})
def run(stage: str):
    import os

    os.environ["TORCH_EXTENSIONS_DIR"] = "/cache/torch-anyone"
    import anyone_gpu

    result = anyone_gpu.run(stage)
    cache.commit()
    return result


@app.local_entrypoint()
def main(stage: str = "baseline"):
    cost = float(json.loads(subprocess.check_output(["modal", "billing", "summary", "--json"]))["metered_cost"])
    print("Workspace cost", cost)
    if not 0 <= cost < 120:
        raise RuntimeError("Metered cost stop")
    result = run.remote(stage)
    out = LAB / "gpu" / stage
    out.mkdir(exist_ok=True, parents=True)
    for name, data in result.items():
        (out / Path(name).name).write_bytes(data)
    print(out, list(result))
