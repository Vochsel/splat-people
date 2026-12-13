"""The anim4d driving video on its own app (only the Wan image is built), e.g. when the main app's images are stale:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run experiments/anim4d/modal_anim4d_video.py --clip talk --base apose-w-head
"""
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(Path(__file__).parent))
import modal_anim4d as ma  # noqa: E402
import modal_orbit as mo  # noqa: E402
import modal_splat as ms  # noqa: E402

app = modal.App("splat-people-anim4d-video")
image = mo.wan22_image.add_local_python_source("modal_splat", "modal_orbit", "modal_anim4d")
video = app.function(image=image, volumes={"/models": mo.models, "/vol": ms.vol}, gpu="A100-80GB", memory=196608,
                     timeout=2 * 3600, serialized=True)(ma.video)


@app.local_entrypoint()
def main(clip: str, base: str = ma.BASE):
    video.remote(clip.split(","), base=base)
    for c in clip.split(","):
        ma._get(f"/_anim/{c}/clip.mp4", ROOT / "out" / "_anim" / f"{c}.mp4")
