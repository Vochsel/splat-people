"""Modal side of the main route: HumanOrbit frames + cameras -> cut-outs -> splat (and the close-up merge).

pipeline/make.py starts `person` and pulls the results; you shouldn't need to call anything here directly.
Everything intermediate lives on the Modal volume "splat-people":
  /_humanorbit_in/<run>.png     input image for each orbit
  /_humanorbit/<run>/           HumanOrbit frames + VGGT bundle-adjusted cameras
  /<run>/scene, /<run>/gsplat2  training scene and trainer output (metrics, held-out renders)
  /<run>/<run>.ply + .json      the cropped splat and its viewer orientation
"""

import json
from pathlib import Path

import modal

app = modal.App("splat-people")
vol = modal.Volume.from_name("splat-people", create_if_missing=True)
VOL = Path("/vol")

# --- images ---------------------------------------------------------------

prep_image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .run_commands("apt-get update && apt-get install -y ffmpeg")
    .pip_install("rembg[cpu]==2.0.67", "pillow", "numpy")
    .env({"U2NET_HOME": "/models/u2net"})
    # bake BiRefNet weights into the image so runs never depend on a GitHub download
    .run_commands("python -c \"from rembg import new_session; new_session('birefnet-general')\"")
)

GSPLAT_TAG = "v1.5.3"
train_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .run_commands("apt-get update && apt-get install -y git build-essential libgl1 libglib2.0-0")
    .pip_install(
        "torch==2.4.1", "torchvision==0.19.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install("numpy<2", "ninja", "jaxtyping", "rich", "setuptools", "wheel")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0", "MAX_JOBS": "8", "CC": "gcc", "CXX": "g++"})
    .run_commands(
        f"git clone --depth 1 --recurse-submodules --shallow-submodules --branch {GSPLAT_TAG} https://github.com/nerfstudio-project/gsplat.git /opt/gsplat",
        "cd /opt/gsplat && pip install --no-build-isolation .",
        "cd /opt/gsplat/examples && pip install --no-build-isolation -r requirements.txt",
    )
)

train2_image = train_image.add_local_file(Path(__file__).parent / "train_splat.py", "/root/train_splat.py")
tiles_image = train2_image.add_local_file(Path(__file__).parent / "train_tiles.py", "/root/train_tiles.py")


face_image = train_image.pip_install("numba==0.60.0", "numpy<2")
for script in ("train_splat", "face_detail", "face_registration", "face_surface"):
    face_image = face_image.add_local_file(Path(__file__).with_name(script + ".py"), "/root/" + script + ".py")


@app.function(image=face_image, volumes={"/vol": vol}, gpu=["A100-40GB", "A100-80GB", "L40S"],
              cpu=5, memory=24576, timeout=600)
def refine_portrait(name: str, base: str):
    """Keep the unrefined files intact so a failed pass never loses a completed splat."""
    import subprocess
    import time

    vol.reload()
    dest = VOL / name / "portrait"
    start = time.monotonic()
    subprocess.run(["python", "-u", "face_detail.py", name, str(dest), base], check=True)
    vol.commit()
    meta = json.loads((dest / f"{name}.json").read_text())
    return {"splats": meta["splats"], "sourcePSNR": meta["sourcePSNR"], "seconds": round(time.monotonic()-start, 1)}


@app.local_entrypoint()
def portrait(name: str):
    """Reprocess an existing human run without generating another orbit."""
    import re

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run name")
    run = Path(__file__).parent.parent / "out" / name / "run.json"
    if not run.exists():
        raise ValueError("Use a local run with an out/<name>/run.json")
    spec = json.loads(run.read_text()).get("spec")
    print(refine_portrait.remote(name, spec["base"] if spec else name))
    fetch_result(name, portrait=True)


# --- steps ----------------------------------------------------------------

CROP_SCRIPT = r'''
import json, sys, numpy as np
sys.path.insert(0, "/opt/gsplat/examples")
from datasets.colmap import Parser

scene, ply_in, ply_out, meta_out = sys.argv[1:5]
min_logit = float(sys.argv[5]) if len(sys.argv) > 5 else -4.0  # sigmoid(-4) ~ 0.018
p = Parser(data_dir=scene, factor=1, normalize=True, test_every=100000)
# person points: the camera solve's points, minus the near-white background ones
pts, rgb = p.points, p.points_rgb.astype(np.float32)
person = pts[rgb.sum(1) < 3 * 235]
lo, hi = np.percentile(person, 1, 0), np.percentile(person, 99, 0)
pad = (hi - lo) * 0.08
lo, hi = lo - pad, hi + pad
center = (lo + hi) / 2

# read gsplat's binary ply (all float32 props)
with open(ply_in, "rb") as f:
    header = b""
    while not header.endswith(b"end_header\n"):
        header += f.readline()
    lines = header.decode().splitlines()
    n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
    props = [l.split()[-1] for l in lines if l.startswith("property")]
    data = np.frombuffer(f.read(), dtype=np.float32, count=n * len(props)).reshape(n, len(props))
xyz = data[:, :3]
keep = np.all((xyz > lo) & (xyz < hi), axis=1)
# drop near-transparent splats too
op = data[:, props.index("opacity")]
keep &= op > min_logit
data = data[keep]
print(f"kept {keep.sum()} / {n} splats")
new_header = header.decode().replace(f"element vertex {n}", f"element vertex {len(data)}")
with open(ply_out, "wb") as f:
    f.write(new_header.encode())
    f.write(data.astype(np.float32).tobytes())

# viewer orientation: up = normal of the camera orbit plane, front = first camera (front.png)
cams = p.camtoworlds[:, :3, 3]
_, _, vt = np.linalg.svd(cams - cams.mean(0))
up = vt[2]
cam_up = -p.camtoworlds[:, :3, 1].mean(0)  # OpenCV: camera y points down
if up @ cam_up < 0:
    up = -up
fwd = cams[0] - center
fwd -= (fwd @ up) * up
fwd /= np.linalg.norm(fwd)
right = np.cross(up, fwd)
R = np.stack([right, up, fwd])  # rows: world -> viewer (X right, Y up, Z toward front camera)
local = (person - center) @ R.T
json.dump({
    "center": center.tolist(),
    "rotation": R.tolist(),
    "height": float(np.percentile(local[:, 1], 99) - np.percentile(local[:, 1], 1)),
    "splats": int(len(data)),
}, open(meta_out, "w"), indent=2)
'''


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=8, memory=16384, timeout=3600)
def scene_from_orbit(name: str, src: str):
    """HumanOrbit result (/_humanorbit/<src>: frames + VGGT bundle-adjusted cameras) -> /<name>/scene for the v2 trainer.
    Also places the original image on frame 0 (scene/anchor): the close-up merge needs that mapping."""
    import shutil
    import struct
    import subprocess

    from PIL import Image

    vol.reload()
    ho, scene = VOL / "_humanorbit" / src, VOL / name / "scene"
    subprocess.run(["rm", "-rf", str(scene)])
    for d in ("images", "rgba"):
        (scene / d).mkdir(parents=True)
    shutil.copytree(ho / "sparse_vggt", scene / "sparse")
    (scene / "sparse" / "points.ply").unlink(missing_ok=True)
    names = []  # frames the bundle adjustment kept
    with open(scene / "sparse" / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(64)
            n = b""
            while (c := f.read(1)) != b"\0":
                n += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            names.append(n.decode())
    names.sort()  # the reconstruction lists them in no particular order
    frames, ext = ho / "orbit" / "images_original", ".jpg"
    if (ho / "orbit" / "images_png").exists():  # lossless copies (HumanOrbit's own frames are JPEG quality 75)
        frames, ext = ho / "orbit" / "images_png", ".png"
    for n in names:
        img = Image.open(frames / (n.rsplit(".", 1)[0] + ext)).convert("RGB")
        img.save(scene / "images" / n, quality=97)
    # anchor: where the original image sits in frame 0. HumanOrbit crops, scales and re-centres the person, so the
    # original maps onto the first frame by scale + shift; estimate it from the two cut-outs, refine on the pixels.
    try:
        import cv2
        import numpy as np
        from rembg import new_session, remove

        first = next((x for x in names if x.startswith("000.")), None)
        if first is None:
            raise RuntimeError("the camera solve dropped the first frame")
        session = new_session("birefnet-general")
        srcim = Image.open(ho / "orbit" / "original_image.jpg").convert("RGB")
        pre = Image.open(ho / "orbit" / "preprocessed_image.jpg").convert("RGB")
        cut = remove(srcim, session=session)
        ms_, mp_ = np.asarray(cut)[..., 3] > 127, np.asarray(remove(pre, session=session))[..., 3] > 127

        def box(m):
            ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
            return xs[0], xs[-1], ys[0], ys[-1]
        sx0, sx1, sy0, sy1 = box(ms_)
        px0, px1, py0, py1 = box(mp_)
        k = (sy1 - sy0) / (py1 - py0)  # source px per preprocessed px
        warp = np.array([[k, 0, (sx0 + sx1) / 2 - k * (px0 + px1) / 2], [0, k, sy1 - k * py1]], np.float32)
        try:
            g_pre = cv2.cvtColor(np.asarray(pre), cv2.COLOR_RGB2GRAY)
            g_src = cv2.cvtColor(np.asarray(srcim), cv2.COLOR_RGB2GRAY)
            _, warp = cv2.findTransformECC(g_pre, g_src, warp, cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                           (ms_ * 255).astype(np.uint8), 5)  # mask is on the source image
            print("anchor: refined on pixels")
        except Exception as e:  # keep the cut-out estimate
            print(f"anchor: pixel refinement skipped ({e})")
        (scene / "anchor").mkdir()
        cut.save(scene / "anchor" / "front.png")
        (scene / "anchor" / "front.json").write_text(json.dumps({
            "frame": first, "pre_to_src": warp.tolist(), "pre_w": pre.width, "pre_h": pre.height}))
        print(f"anchor: source {srcim.size} -> frame {first}, {k:.2f} source px per frame px")
    except Exception as e:
        print(f"anchor: not made ({e})")
    vol.commit()
    print(f"{len(names)} frames at {img.size}")
    return names


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=1800)
def cutout_png(name: str, files: list):
    """BiRefNet cut-outs for a few frames of /<name>/scene/images -> scene/rgba/<stem>.png.
    Mapped over many containers at once: the cut-outs were the slowest step when done in one container."""
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    vol.reload()
    scene = VOL / name / "scene"
    session = new_session("birefnet-general")
    for f in files:
        img = Image.open(scene / "images" / f).convert("RGB")
        # Straight alpha. rembg.remove() returns RGB already multiplied by alpha, and the trainer composites
        # rgb * alpha over its background, so soft edges trained as colour * alpha^2: a dark outline wherever light
        # skin or hair met the backdrop. Take only the mask, keep the frame's own colours, and un-mix the grey
        # backdrop from the edge pixels: C = F * a + bg * (1 - a)  ->  F = (C - bg * (1 - a)) / a.
        # (Found and fixed by @naundob.)
        a = np.asarray(remove(img, session=session, only_mask=True), np.float32)[..., None] / 255
        c = np.asarray(img, np.float32)
        bg = np.median(c[a[..., 0] < 0.02], axis=0) if (a < 0.02).any() else np.full(3, 128, np.float32)
        fg = np.where(a > 0.98, c, (c - bg * (1 - a)) / np.maximum(a, 0.1))
        rgba = np.concatenate([np.clip(fg, 0, 255), a * 255], -1).round().astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(scene / "rgba" / (f.rsplit(".", 1)[0] + ".png"))
    vol.commit()



@app.function(image=train2_image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600)
def train2(name: str, steps: int = 10000, cap: int = 1_000_000, sh_degree: int = 0, anchor: float = 0.0):
    """Train /<name>/scene -> /<name>/<name>.ply + .json and /<name>/gsplat2/{metrics.json, eval/*.jpg}.
    train_splat.py has more switches (alignment rounds, robust, soft edges); they all tested worse, see
    experiments/NOTES.md."""
    import subprocess

    vol.reload()
    scene = VOL / name / "scene"
    result = VOL / name / "gsplat2"
    subprocess.run(["rm", "-rf", str(result)])
    result.mkdir(parents=True)
    subprocess.run(["python", "/root/train_splat.py", "--scene", str(scene), "--result", str(result),
                    "--steps", str(steps), "--cap", str(cap), "--sh-degree", str(sh_degree),
                    "--anchor", str(anchor)], check=True)
    _crop2(name, scene)
    vol.commit()
    return json.loads((result / "metrics.json").read_text())


def _crop2(name: str, scene: Path):
    """Crop to the person. MCMC keeps many faint Gaussians that add up; only drop the ones it treats as dead
    (opacity < 0.005)."""
    import subprocess

    root = VOL / name
    Path("/tmp/crop.py").write_text(CROP_SCRIPT)
    subprocess.run(["python", "/tmp/crop.py", str(scene), str(root / "gsplat2" / "export.ply"),
                    str(root / f"{name}.ply"), str(root / f"{name}.json"), "-5.3"], check=True)


@app.function(image=tiles_image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600)
def merge_tiles(name: str, spec: dict):
    """spec: {"base": run, "source": [w, h], "tiles": [{"name": run, "box": [x0, y0, x1, y1]}]}. Every run named in
    it must already have its orbit, cameras and its own splat. Each tile's splat is moved into the base's world
    and cross-faded with its neighbours by height (train_tiles.py, composite mode)."""
    import subprocess

    vol.reload()
    root = VOL / name
    result = root / "gsplat2"
    subprocess.run(["rm", "-rf", str(result)])
    result.mkdir(parents=True)
    (root / "tiles.json").write_text(json.dumps(spec))
    subprocess.run(["python", "/root/train_tiles.py", "--spec", str(root / "tiles.json"), "--result", str(result)],
                   check=True)
    _crop2(name, VOL / spec["base"] / "scene")
    vol.commit()
    return json.loads((result / "metrics.json").read_text()) if (result / "metrics.json").exists() else {}


# --- one person, end to end, as ONE job on Modal (the laptop can go to sleep) ----------------------------------

def _status(name, step, message, state="live", **extra):
    vol.reload()
    (VOL / name).mkdir(exist_ok=True)
    (VOL / name / "status.json").write_text(json.dumps({"step": step, "state": state, "message": message, **extra}))
    vol.commit()


@app.function(image=prep_image, volumes={"/vol": vol}, timeout=3600)
def splat_run(run: str, sh_degree: int = 0) -> dict:
    """One finished orbit (/_humanorbit/<run>) -> frames + cut-outs -> its own splat."""
    names = scene_from_orbit.remote(run, run)
    chunks = [names[i:i + 6] for i in range(0, len(names), 6)]
    list(cutout_png.map([run] * len(chunks), chunks))
    return train2.remote(run, sh_degree=sh_degree)


@app.function(image=prep_image, volumes={"/vol": vol}, timeout=8 * 3600)
def person(name: str, spec: dict | None, area: int = 921600, fast: bool = True, sh_degree: int = 0,
           skip_orbits: bool = False, orbit_model: str = "humanorbit", subject: str = "person",
           face_detail: bool = True):
    """/_humanorbit_in/<run>.png for every run -> HumanOrbit orbits (in parallel) -> one splat per orbit (in
    parallel) -> with a spec, the close-ups merged into /<name>/<name>.ply. Without one, <name> is a single orbit.
    orbit_model: "humanorbit" (Wan 2.1 + HumanOrbit's LoRA), or "wan22-orbit" / "wan22-rotate" (Wan 2.2 + an orbit
    or turntable LoRA; `subject` names what's in the photo, e.g. "sneaker", so it works on objects too).
    Needs both apps deployed (make.py does that). Progress goes to /<name>/status.json."""
    runs = list(dict.fromkeys([spec["base"], *(t["name"] for t in spec["tiles"])])) if spec else [name]
    try:
        if not skip_orbits:
            if orbit_model == "humanorbit":
                _status(name, "orbit", f"Modal A100: {len(runs)} HumanOrbit orbit(s) + cameras, in parallel")
                orbit = modal.Function.from_name("splat-people-orbit", "orbit")
                calls = [orbit.spawn([r], fast, 81, 50, 5.0, "", False, area) for r in runs]
            else:
                lora = orbit_model.split("-", 1)[1]
                _status(name, "orbit", f"Modal A100: {len(runs)} Wan 2.2 {lora} video(s) + cameras, in parallel")
                orbit = modal.Function.from_name("splat-people-orbit", "orbit22")
                calls = [orbit.spawn([r], lora, subject, area, fast) for r in runs]
            for c in calls:
                c.get()
        _status(name, "train", f"Modal L40S: cut-outs + a splat for each of {len(runs)} orbit(s)")
        metrics = dict(zip(runs, splat_run.map(runs, kwargs={"sh_degree": sh_degree})))
        if spec:
            _status(name, "merge", "Modal: aligning the head close-up to the full body, cross-fading at the collar")
            metrics[name] = merge_tiles.remote(name, spec)
        refined = False
        message = "Splat ready"
        if face_detail and orbit_model == "humanorbit" and sh_degree == 0 and subject == "person":
            _status(name, "detail", "Refining facial detail against the original image and orbit")
            try:
                metrics["portraitDetail"] = refine_portrait.remote(name, spec["base"] if spec else name)
                refined = True
                message = "Splat ready with portrait detail"
            except Exception as exc:
                # Missing frame 0 or a failed alignment must never discard a usable reconstruction.
                print("Portrait refinement unavailable:", exc)
                message = "Base splat ready. Portrait refinement failed."
        vol.reload()
        (VOL / name / "metrics_all.json").write_text(json.dumps(metrics, indent=1))
        vol.commit()
        _status(name, "done", message, state="done", portraitDetail=refined)
    except BaseException as e:
        _status(name, "error", f"Failed: {str(e)[-400:]}", state="error")
        raise


# --- HD experiment: extra high-res views (e.g. Nano Banana 3) as a detail pass -------------------------------


@app.function(image=train2_image, volumes={"/vol": vol}, gpu="L40S", timeout=4 * 3600)
def train_hd(name: str, src: str, views: str, hd_share: float = 0.3, steps: int = 10000, hd_sigma: float = 1.5,
             hd_agree: float = 0.08, hd_weight: float = 2.0):
    """Copy /<src>/scene (frames, cut-outs, cameras) to /<name>/scene, add /_hd/<views>/ (register_hd.py output)
    as scene/hd, and train with train_splat.py --hd. hd_share=0 is the control: the same extra steps, orbit only."""
    import shutil
    import subprocess

    vol.reload()
    scene, result = VOL / name / "scene", VOL / name / "gsplat2"
    subprocess.run(["rm", "-rf", str(VOL / name)])
    shutil.copytree(VOL / src / "scene", scene)
    shutil.copytree(VOL / "_hd" / views, scene / "hd")
    result.mkdir(parents=True)
    subprocess.run(["python", "/root/train_splat.py", "--scene", str(scene), "--result", str(result),
                    "--steps", str(steps), "--hd", str(scene / "hd"), "--hd-share", str(hd_share),
                    "--hd-sigma", str(hd_sigma), "--hd-agree", str(hd_agree),
                    "--hd-weight", str(hd_weight)], check=True)
    _crop2(name, scene)
    vol.commit()
    return json.loads((result / "metrics.json").read_text())


# --- local helpers ----------------------------------------------------------


def fetch_result(name: str, portrait: bool = False):
    """Download <name>.ply/.json from the volume into the viewer and add it to the manifest."""
    dest = Path(__file__).parent.parent / "viewer/public/splats"
    dest.mkdir(parents=True, exist_ok=True)
    folder = f"/{name}/portrait" if portrait else f"/{name}"
    # Do not truncate a working local PLY if a large transfer is interrupted.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=dest) as tmp:
        for ext in ("ply", "json"):
            with open(Path(tmp) / f"{name}.{ext}", "wb") as f:
                for chunk in vol.read_file(f"{folder}/{name}.{ext}"):
                    f.write(chunk)
        for ext in ("ply", "json"):
            (Path(tmp) / f"{name}.{ext}").replace(dest / f"{name}.{ext}")
    try:  # drop the unused colour coefficients: about a quarter of the download for the viewer
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from slim_ply import slim
        print(f"{name}.ply: {slim(dest / f'{name}.ply')}")
    except Exception as e:
        print(f"slim skipped: {e}")
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest = [m for m in manifest if m != name] + [name]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"-> {dest / name}.ply")


@app.local_entrypoint()
def hd_test(src: str = "ben-body", views: str = "ben-nb3", steps: int = 10000, share: float = 0.3,
            weight: float = 2.0, tag: str = "", control: bool = True):
    """The HD experiment: control (share 0: same extra steps, orbit only) and hd variant, in parallel."""
    calls = {f"{src}-hd{tag}": train_hd.spawn(f"{src}-hd{tag}", src, views, share, steps, 1.5, 0.08, weight)}
    if control:
        calls[f"{src}-hdc"] = train_hd.spawn(f"{src}-hdc", src, views, 0.0, steps)
    for k, c in calls.items():
        m = c.get()
        e = m["eval"][-1]["all"]
        print(k, {a: round(b, 3) for a, b in e.items()}, "agree:", m.get("hd_agree"))
