"""Generate synchronized 4DAnyone target videos and train native 4DGS on Modal."""
import json
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
LAB = ROOT / "out/lab"
app = modal.App("splat-people-360")
models = modal.Volume.from_name("humanorbit-models")
work = modal.Volume.from_name("splat-people")
REPO = "9a3b3caa0ca48629ec6d269bba5b842ad83c3ed0"
GVHMR = "6ec3ca39336c50492c0fae65fba2fb831fc7d866"
ASSET = Path("/models/lhmpp/pretrained_models/human_model_files/smplx/SMPLX_NEUTRAL.npz")
WEIGHTS = Path("/models/anyone-9a3b3caa")
DATA = Path("/vol/_anyone")
src = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11").run_commands("apt-get update && apt-get install -y curl git patch ffmpeg libgl1 libglib2.0-0 build-essential ninja-build")
       .run_commands(f"mkdir /opt/anyone && curl -fsSL --retry 3 https://codeload.github.com/ant-research/4DAnyone/tar.gz/{REPO} | tar xz -C /opt/anyone --strip-components=1",
                     f"cd /opt/anyone && git init third_party/GVHMR && cd third_party/GVHMR && git fetch --depth=1 https://github.com/zju3dv/GVHMR.git {GVHMR} && git checkout FETCH_HEAD")
       .env({"PYTHONPATH": "/opt/anyone", "HF_HUB_DISABLE_XET": "1"}))
probe = (modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "huggingface-hub>=1.5,<2")
         .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
         .add_local_dir(LAB / "review/4DAnyone/fdanyone", "/root/fdanyone", ignore=["**/__pycache__/**"]))


def body():
    import numpy as np
    path = ASSET.resolve(strict=True)
    with np.load(path, allow_pickle=False) as model:
        print(path.name, path.stat().st_size, model["v_template"].shape, model["shapedirs"].shape, flush=True)
        if model["v_template"].shape != (10475, 3) or model["weights"].shape != (10475, 55):
            raise ValueError("Unexpected SMPL-X topology")
    return path


@app.function(image=probe, volumes={"/models": models}, timeout=1200, retries=0)
def prepare():
    from fdanyone import assets
    from fdanyone.download import ensure_foreground_model
    from huggingface_hub import snapshot_download
    body()
    WEIGHTS.mkdir(exist_ok=True)
    snapshot_download(assets.HF_REPO_ID, revision=assets.HF_REVISION, local_dir=WEIGHTS,
                      allow_patterns=list(assets.MODEL_FILES), max_workers=4)
    ensure_foreground_model(WEIGHTS)
    models.commit()
    return {p: (WEIGHTS/p).stat().st_size for p in assets.MODEL_FILES}


def budget():
    cost = float(json.loads(subprocess.check_output(["modal", "billing", "summary", "--json"]))["metered_cost"])
    print("Workspace metered", cost)
    if not 0 <= cost < 120:
        raise RuntimeError("Metered cost stop")


infer = (src.pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
         .run_commands("pip install -r /opt/anyone/requirements.txt")
         .add_local_file(Path(__file__).with_name("4danyone-lossless.patch"), "/tmp/lossless.patch", copy=True)
         .run_commands("cd /opt/anyone && git apply /tmp/lossless.patch"))


@app.function(image=infer, gpu="H100", volumes={"/models": models, "/vol": work}, memory=65536,
              cpu=8, timeout=2400, max_containers=1, retries=0)
def generate(video: bytes):
    import hashlib

    body()
    smpl = WEIGHTS / "body_models/smplx/SMPLX_NEUTRAL.npz"
    smpl.parent.mkdir(parents=True, exist_ok=True)
    if not smpl.exists():
        smpl.symlink_to(ASSET)
    source = DATA / "curls.mp4"
    DATA.mkdir(exist_ok=True)
    if source.exists() and hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(video).digest():
        raise ValueError("Existing performance differs")
    if not source.exists():
        source.write_bytes(video)
    work.commit()
    result = DATA / "curls24"
    if not (result / "metadata.json").exists():
        subprocess.run(["python", "-u", "inference.py", "--video_path", str(source),
                        "--output_dir", str(result), "--model_dir", str(WEIGHTS),
                        "--views_per_layer", "12", "--layer_pitches", "[-6,18]", "--target_fps", "18",
                        "--attention_backend", "sdpa"], cwd="/opt/anyone", check=True)
        work.commit()
    return (result / "metadata.json").read_text()[:600]


train_image = (infer.env({"TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "6", "CC": "gcc", "CXX": "g++"})
               .pip_install("packaging", "ninja", "setuptools<82", "wheel")
               .run_commands(
                   "pip install --no-build-isolation 'gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@937e29912570c372bed6747a5c9bf85fed877bae'",
                   "python -c 'from fdanyone.reconstruction.kernels import extension; extension()'"))


cached = train_image.add_local_file(Path(__file__).with_name("cached_batches.py"), "/opt/anyone/cached_batches.py")


@app.function(image=cached, gpu="H100", volumes={"/models": models, "/vol": work},
              cpu=10, memory=98304, timeout=7200, max_containers=1, retries=0)
def reconstruct():
    # Keep the cache local to this trainer. Checkpoints remain compatible with upstream.
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    output = DATA / "curls-fit"
    if not (DATA / "curls24/metadata.json").exists():
        raise FileNotFoundError("Complete the generated camera grid first")
    settings = {
        "steps": 30000, "perceptual_start_step": 22500,
        "save_every": 2500, "log_every": 250, "loader_workers": 6,
    }
    subprocess.run([
        "python", "-u", "-c",
        "from cached_batches import batches; "
        "import fdanyone.reconstruction.train as trainer; trainer.batches = batches; "
        "from fdanyone.reconstruction.pipeline import run; "
        f"run('{DATA}/curls24', '{output}', {settings!r}, model_dir='{WEIGHTS}', resume=True)",
    ], cwd="/opt/anyone", check=True)
    work.commit()
    return (output / "checkpoints/latest.npz").stat().st_size


@app.function(image=cached, volumes={"/vol": work}, timeout=240, max_containers=1, retries=0)
def check():
    import torch
    import gsplat
    from fdanyone.reconstruction.kernels import extension
    import tempfile
    from cached_batches import batches
    from fdanyone.io import lock_output
    from fdanyone.reconstruction import train
    from fdanyone.reconstruction.data import staging_directory
    train.batches = batches
    with tempfile.TemporaryDirectory(dir="/vol") as tmp:
        target = Path(tmp) / "test"
        with lock_output(target), staging_directory(target) as staging:
            (staging / "probe").write_text("ok")
        assert (target / "probe").read_text() == "ok"
    return (str(torch.__version__), str(gsplat.__version__), extension().__name__)


@app.function(image=infer, volumes={"/vol": work}, timeout=240, retries=0)
def contact():
    from io import BytesIO
    import av
    from PIL import Image
    result = DATA / "curls24"
    sheet = Image.new("RGB", (4 * 264, 2 * 480))
    for j, i in enumerate((0, 3, 6, 9, 12, 15, 18, 21)):
        with av.open(str(result / f"videos/{i:02d}.mp4")) as video:
            frame = next(frame for k, frame in enumerate(video.decode(video=0)) if k == 45)
            tile = frame.to_image()
            tile.thumbnail((264, 480))
            sheet.paste(tile, ((j%4)*264, (j//4)*480))
    buf = BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


@app.function(image=train_image, volumes={"/vol": work}, gpu="H100", timeout=300, max_containers=1, retries=0)
def front(camera_id: int):
    # Fixed pose throughout playback. Read only the render archive, never the optimizer pickle.
    import tempfile
    import numpy as np
    from fdanyone.reconstruction.render import render_video
    path = DATA / "curls-fit/checkpoints/latest.npz"
    with np.load(path, allow_pickle=False) as model:
        meta = json.loads(model["metadata"].tobytes())
    camera = meta["cameras"][camera_id]
    print("Rendering", meta["step"], camera["name"], flush=True)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        trajectory = folder / "front.json"
        trajectory.write_text(json.dumps([dict(camera=camera, time=t) for t in meta["times"]]))
        render_video(path, folder / "preview", kind=str(trajectory), background="gray")
        return (folder / "preview/rgb.mp4").read_bytes()


detail_image = train_image.add_local_file(Path(__file__).with_name("view_residual.py"), "/root/view_residual.py")


@app.function(image=detail_image, volumes={"/vol": work}, gpu="H100", cpu=6, memory=32768,
              timeout=540, max_containers=1, retries=0)
def residual(extra=None):
    from view_residual import run
    return run(DATA / "curls-fit", extra=extra)


def fork_checkpoint(source, target, settings):
    """Extend only the horizon of a completed fit. Keep the original PT and NPZ intact."""
    import torch

    if source.resolve() == target.resolve():
        raise ValueError("Use a separate output for the continuation")
    if target.exists():
        return  # The upstream resume path validates this run's saved settings.
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if (state["step"] != state["config"]["steps"] or state["step"] != 100000
            or settings["steps"] != 200000):
        raise ValueError("Expected the finished Curls 100k checkpoint")
    # Upstream checks the entire numerical recipe including the step limit.
    # Leave resolved prune/densification cutoffs and optimizer/RNG state unchanged.
    state["config"] = {**state["config"], "steps": settings["steps"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".fork")
    torch.save(state, temp)
    temp.replace(target)
    print("Forked full optimizer state at step", state["step"], flush=True)


fast = cached.add_local_file(Path(__file__).with_name("fast_training.py"), "/opt/anyone/fast_training.py")
fast = fast.add_local_file(Path(__file__).with_name("fast_ssim.py"), "/opt/anyone/fast_ssim.py")


@app.function(image=fast, gpu="H100", volumes={"/models": models, "/vol": work},
              cpu=8, memory=49152, timeout=9900, max_containers=1, retries=0)
def longer(extend: bool = False, fused: bool = False):
    """Train to 100k or continue the completed 100k fit for another 100k."""
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    from cached_batches import batches
    from fdanyone.download import ensure_perceptual_vgg19
    from fdanyone.reconstruction import train
    from fdanyone.reconstruction.data import TrainingData
    from fdanyone.reconstruction.initialization import InitialPoints
    from fdanyone.reconstruction.settings import training_settings
    from fdanyone.reconstruction.render import render_video

    train.batches = batches
    original = DATA / "curls-fit"
    dest = DATA / ("curls-200k" if extend else "curls-100k")
    dest.mkdir(exist_ok=True)
    settings = training_settings(dict(steps=100000, perceptual_start_step=75000,
                                      save_every=2000, log_every=500, loader_workers=6,
                                      perceptual_weights=str(ensure_perceptual_vgg19(WEIGHTS))))
    checkpoint = dest / "checkpoints/latest.pt"
    if extend:
        settings["steps"] = 200000
        fork_checkpoint(DATA / "curls-100k/checkpoints/latest.pt", checkpoint, settings)
    print("Cloud training", torch.cuda.get_device_name(), dest, settings["steps"], flush=True)
    data = TrainingData(original / "data", image_scale=settings["image_scale"])
    points = InitialPoints(original / "initialization")
    from fdanyone.reconstruction import losses
    stock = losses.ssim
    try:
        if fused:
            from fast_ssim import fast_ssim
            losses.ssim = fast_ssim
            print("Using fused FP32 SSIM with all VGG views", flush=True)
        ckpt = train.train(data, points, dest, settings, "cuda", resume=checkpoint.is_file())
    finally:
        losses.ssim = stock
    work.commit()
    if not (dest / "render").exists():
        render_video(ckpt.with_suffix(".npz"), dest / "render", device="cuda")
    output = dest / (dest.name + ".mp4")
    if not output.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-n", "-i", str(dest/"render/rgb.mp4"),
                        "-i", str(DATA/"curls.mp4"), "-map", "0:v", "-map", "1:a", "-c", "copy",
                        "-shortest", "-movflags", "+faststart", str(output)], check=True)
    work.commit()
    return str(output)


@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": work},
              cpu=0.125, memory=512, timeout=13800, max_containers=1, retries=0)
def after_100k(fused: bool = False):
    """Wait on CPU for up to 40 minutes, then make one bounded GPU call."""
    import time

    parent = DATA / "curls-100k"
    deadline = time.monotonic() + 2400
    print("Waiting on CPU for the completed 100k export", flush=True)
    while time.monotonic() < deadline:
        work.reload()
        movie = parent / "curls-100k.mp4"
        if movie.is_file() and movie.stat().st_size and (parent / "checkpoints/latest.pt").is_file():
            print("100k export found. Starting 200k continuation.", flush=True)
            return longer.remote(extend=True, fused=fused)
        time.sleep(30)
    raise TimeoutError("100k did not finish in time. No continuation GPU requested.")


def download(src, path):
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        for chunk in work.read_file(str(src.relative_to("/vol"))):
            f.write(chunk)
    temp.replace(path)
    print(path, path.stat().st_size)


def fetch():
    for src, name in [("checkpoints/latest.npz", "curls.npz"), ("render/rgb.mp4", "curls-orbit.mp4"),
                      ("train.jsonl", "curls-train.jsonl")]:
        download(DATA / "curls-fit" / src, LAB / name)


bench_image = fast.add_local_file(Path(__file__).with_name("benchmark_training.py"), "/opt/anyone/benchmark_training.py")


@app.function(image=bench_image, gpu="H100", volumes={"/models": models, "/vol": work},
              cpu=4, memory=24576, timeout=240, max_containers=1, retries=0)
def measure():
    from benchmark_training import run
    return run(DATA, WEIGHTS / "perceptual/imagenet-vgg-verydeep-19-conv.safetensors")


trial = (fast.add_local_file(Path(__file__).with_name("refine.py"), "/opt/anyone/refine.py")
         .add_local_file(Path(__file__).with_name("face_supervision.py"), "/opt/anyone/face_supervision.py"))


@app.function(image=trial, gpu="H100", volumes={"/models": models, "/vol": work},
              cpu=6, memory=32768, timeout=480, max_containers=1, retries=0)
def compare_refinement(snapshot: bytes, guidance: bytes, reuse: str = ''):
    import os
    import shutil
    import tempfile
    import uuid
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from refine import run, MODES
    Path("/tmp/curls-80000.npz").write_bytes(snapshot)
    Path("/tmp/refine-input.npz").write_bytes(guidance)
    out = DATA / ("experiment-" + uuid.uuid4().hex[:10])
    print("Separate output", out, flush=True)
    dest = Path(tempfile.mkdtemp())
    out.mkdir()

    def publish(mode, path):
        shutil.copyfile(path, out / (mode + ".npz"))
        work.commit()

    if reuse:
        import re
        if not re.fullmatch("experiment-[0-9a-f]{10}", reuse):
            raise ValueError("Invalid experiment ID")
        for mode in MODES:
            source = DATA/reuse/(mode+".npz")
            if source.exists():
                (dest/mode).mkdir()
                shutil.copyfile(source,dest/mode/"model.npz")
                publish(mode,dest/mode/"model.npz")
                print("Reusing", reuse, mode, flush=True)
    result = run(DATA / "curls-fit/data", WEIGHTS / "perceptual/imagenet-vgg-verydeep-19-conv.safetensors",
                 dest, publish=publish)
    (out / "result.json").write_text(json.dumps(result))
    work.commit()
    for cam in (0,1):
        args = []
        for mode in MODES:
            args.extend(["-framerate", "18", "-i", str(dest/mode/f"{cam}-%03d.png")])
        subprocess.run(["ffmpeg", "-loglevel", "error", "-n", *args,
                        "-filter_complex", "hstack=inputs=3", "-c:v", "libx264rgb",
                        "-crf", "0", "-threads", "5", "-preset", "ultrafast",
                        str(out / f"view-{cam}.mp4")], check=True)
        work.commit()
    return out.name


surface_image = trial.add_local_file(Path(__file__).with_name("scene_flow.py"), "/opt/anyone/scene_flow.py")
surface_image = surface_image.add_local_file(Path(__file__).with_name("surface.py"), "/opt/anyone/surface.py")


@app.function(image=surface_image, gpu="H100", volumes={"/models": models, "/vol": work},
              cpu=6, memory=32768, timeout=600, max_containers=1, retries=0)
def facial_surface(guidance: bytes, moving: bool, bridge: bytes = b"", eye: bytes = b""):
    import os
    import uuid
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from surface import run
    guide = Path("/tmp/surface-input.npz")
    guide.write_bytes(guidance)
    between = None
    if bridge:
        between = Path("/tmp/between.npz")
        between.write_bytes(bridge)
    prefix = "sequence-" if bridge else "moving-" if moving else "surface-"
    upper = None
    if eye:
        upper = Path("/tmp/eye-level.npz")
        upper.write_bytes(eye)
        prefix = "six-"
    output = DATA / (prefix + uuid.uuid4().hex[:10])
    output.mkdir()
    print("Surface trial", output, flush=True)
    run(DATA / "curls-fit/data", WEIGHTS / "perceptual/imagenet-vgg-verydeep-19-conv.safetensors",
        DATA / "curls-100k/checkpoints/latest.npz", guide, output, work.commit, moving=moving,
        between=between, upper=upper, steps=7560 if upper else 6000 if bridge else 3600)
    return output.name


@app.local_entrypoint()
def main(stage: str = "prepare", camera: int = 0, fused: bool = False, reuse: str = ""):
    if reuse and stage != "refine":
        raise ValueError("Only refinement can reuse an experiment")
    if fused and stage not in ("longer", "extend", "resume200"):
        raise ValueError("--fused only applies to longer, extend and resume200")
    if stage == "preview":
        return download(DATA / "curls-fit/checkpoints/latest.npz", LAB / "curls-preview.npz")
    if stage == "target":
        return download(DATA / f"curls24/videos/{camera:02d}.mp4", LAB / f"target-{camera:02d}.mp4")
    if stage == "fetch":
        return fetch()
    budget()
    if stage == "prepare":
        print(prepare.remote())
    elif stage == "generate":
        print(generate.remote((LAB / "curls-speaks.mp4").read_bytes()))
    elif stage == "check":
        print(check.remote())
    elif stage == "combined":
        dest = ROOT / "out/curls360"
        face = (json.loads((dest/"face.json").read_text()), (dest/"face.bin").read_bytes())
        payload = (json.loads((dest/"scene.json").read_text()), (dest/"support.bin").read_bytes(), face)
        (LAB / "combined.mp4").write_bytes(residual.remote(payload))
    elif stage == "residual":
        (LAB / "appearance.mp4").write_bytes(residual.remote())
    elif stage == "front":
        (LAB / f"fit-{camera:02d}.mp4").write_bytes(front.remote(camera))
    elif stage == "contact":
        (LAB / "angles.png").write_bytes(contact.remote())
        for name in ["cameras.json", "metadata.json"]:
            download(DATA / "curls24" / name, LAB / ("curls-" + name))
    elif stage in ("surface", "moving", "sequence", "six"):
        bridge = (LAB/"between.npz").read_bytes() if stage in ("sequence", "six") else b""
        eye = (LAB/"eye-level.npz").read_bytes() if stage == "six" else b""
        aux = "six-input.npz" if eye else "surface-input.npz"
        run_name = facial_surface.remote((LAB/aux).read_bytes(), stage != "surface", bridge, eye)
        print("Completed", run_name)
        names = ["surface-6000.npz", "pair-sweep.mp4"] if bridge else ["surface-3600.npz"]
        if eye:
            names = ["surface-7560.npz", "pair-free.mp4", "pair-12.mp4", "pair-sweep.mp4"]
        for name in names + ["pair-0.mp4", "pair-1.mp4", "pair-11.mp4", "pair-15.mp4"]:
            download(DATA/run_name/name, LAB/f"{run_name}-{name}")
    elif stage == "refine":
        run_name = compare_refinement.remote((LAB/"curls-80000.npz").read_bytes(),
                                              (LAB/"refine-input.npz").read_bytes(), reuse)
        print("Completed", run_name)
        for name in ["result.json", "view-0.mp4", "view-1.mp4"]:
            download(DATA/run_name/name, LAB/f"{run_name}-{name}")
    elif stage == "speed":
        report = measure.remote()
        (LAB / f"speed-{report['step']}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    elif stage == "longer":
        print(longer.remote(fused=fused))
    elif stage == "resume200":
        files = {p.path.rsplit("/", 1)[-1] for p in work.listdir("_anyone/curls-200k/checkpoints")}
        if not {"latest.npz", "latest.pt"} <= files:
            raise ValueError("No committed 200k continuation checkpoint")
        print(longer.remote(extend=True, fused=fused))
    elif stage == "extend":
        print(after_100k.remote(fused=fused))
    elif stage == "reconstruct":
        print(reconstruct.remote())
    else:
        raise ValueError(stage)
