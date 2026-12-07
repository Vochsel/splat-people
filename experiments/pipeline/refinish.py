"""Redo export + crop from an existing Modal checkpoint (no retraining), then download to the viewer.

    uv run pipeline/refinish.py maya [maya-v4 ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

with modal.enable_output(), ms.app.run():
    for name in sys.argv[1:]:
        ms.finish.remote(name)
        ms.fetch_result(name)
        Path(f"out/{name}/status.json").write_text(json.dumps(
            {"step": "done", "state": "done", "message": "Splat ready (high) · re-exported"}))
        print(f"Done: http://127.0.0.1:5199/?name={name}")
