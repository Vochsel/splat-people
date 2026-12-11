"""LHM++ (aigc3d/LHM-plusplus): animatable Gaussian avatar from a few pose-free photos, driven by a bundled SMPL-X motion.

    uv run modal run pipeline/modal_lhm.py --name ben --images a.png,b.png,...

Inputs go to the splat-people volume at /_lhm_in/<name>/, outputs to /_lhm_out/<name>/
(animation mp4 + canonical T-pose 3DGS .ply). Weights live on humanorbit-models under /models/lhmpp.
Code is Apache-2.0; the weights' LICENSE_WEIGHT is non-commercial (see repo).
"""
from pathlib import Path

import modal

app = modal.App("splat-people-lhm")
vol = modal.Volume.from_name("splat-people", create_if_missing=True)
models = modal.Volume.from_name("humanorbit-models", create_if_missing=True)
REPO = "/opt/LHMPP"
W = "/models/lhmpp"

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "ninja-build", "libegl1", "libosmesa6")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9", "FORCE_CUDA": "1", "PYOPENGL_PLATFORM": "egl"})
    .pip_install("torch==2.3.0", "torchvision==0.18.0", "torchaudio==2.3.0", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("xformers==0.0.26.post1", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(f"git clone --recursive https://github.com/aigc3d/LHM-plusplus {REPO}")
    .run_commands("pip install numpy==1.23.0 setuptools==74.0.0 wheel && pip install --no-build-isolation chumpy",
                  f"cd {REPO} && pip install -r requirements.txt && pip install 'rembg[cpu]'")
    .pip_install("spconv-cu121",
                 "https://data.pyg.org/whl/torch-2.3.0%2Bcu121/torch_scatter-2.1.2%2Bpt23cu121-cp310-cp310-linux_x86_64.whl",
                 "https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt23cu121-cp310-cp310-linux_x86_64.whl")
    .run_commands("pip install fvcore iopath && pip install --no-index --no-cache-dir pytorch3d -f "
                  "https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html")
    .run_commands("apt-get update && apt-get install -y clang")
    .run_commands(f"cd {REPO}/lib/pointops && python setup.py install",
                  "pip install --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization/",
                  "pip install --no-build-isolation git+https://github.com/camenduru/simple-knn/")
)


def _link():
    """pretrained_models and motion_video live on the models volume."""
    import os
    os.makedirs(f"{W}/pretrained_models", exist_ok=True)
    os.makedirs(f"{W}/assets_root", exist_ok=True)
    for src, dst in ((f"{W}/pretrained_models", f"{REPO}/pretrained_models"),
                     (f"{W}/assets_root/motion_video", f"{REPO}/motion_video")):
        if not os.path.islink(dst):
            os.makedirs(src, exist_ok=True) if "pretrained" in src else None
            if os.path.exists(dst):
                import shutil
                shutil.rmtree(dst)
            os.symlink(src, dst)


@app.function(image=image, volumes={"/models": models}, timeout=3600)
def fetch():
    import subprocess
    _link()
    subprocess.run(["python", "scripts/download_all.py", "--project-root", f"{W}/assets_root"], cwd=REPO, check=True)
    from modelscope import snapshot_download
    snapshot_download(model_id="Damo_XR_Lab/LHMPP-700M-PixelShuffle", cache_dir=f"{W}/pretrained_models")
    subprocess.run(f"ls {W}/pretrained_models {W}/pretrained_models/Damo_XR_Lab {W}/assets_root/motion_video", shell=True)
    models.commit()


@app.function(image=image, volumes={"/models": models, "/vol": vol}, gpu="L40S", timeout=3600)
def run(name: str, motion: str = "Dance_I", frames: int = 150):
    import glob
    import shutil
    import subprocess
    _link()
    vol.reload()
    out = Path(f"/vol/_lhm_out/{name}")
    out.mkdir(parents=True, exist_ok=True)
    mp = f"{W}/pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle"
    if not Path(mp).exists():
        mp = glob.glob(f"{W}/pretrained_models/**/LHMPP-700M-PixelShuffle", recursive=True)[0]
    print("model", mp, "motions", sorted(Path(f"{REPO}/motion_video").iterdir())[:20], flush=True)
    imgs = f"/vol/_lhm_in/{name}/*.png"
    vid = f"{REPO}/motion_video/{motion}/{motion}.mp4"
    subprocess.run(["python", "scripts/test/test_app_case.py", "--model_path", mp, "--image_glob", imgs,
                    "--motion_video", vid, "--motion_size", str(frames), "--output_dir", str(out / "anim")],
                   cwd=REPO, check=True)
    subprocess.run(["python", "scripts/inference/to_gs_ply.py", "--model_path", mp, "--image_glob", imgs,
                    "--output", str(out / f"{name}-tpose.ply")], cwd=REPO, check=True)
    subprocess.run(f"find {out} -maxdepth 3 | head -40", shell=True)
    vol.commit()


@app.local_entrypoint()
def main(name: str, images: str, motion: str = "Dance_I", frames: int = 150, skip_fetch: bool = False):
    with vol.batch_upload(force=True) as b:
        for i, p in enumerate(images.split(",")):
            b.put_file(p, f"/_lhm_in/{name}/{i:02d}.png")
    if not skip_fetch:
        fetch.remote()
    run.remote(name, motion, frames)
