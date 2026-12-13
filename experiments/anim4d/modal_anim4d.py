"""Animated (4D) splats from one generated video, played back in real time in the browser (viewer/play4d.html).

Not a skeleton: the canonical orbit splat moves through LEARNED motion bases (rigid transforms fitted to the video,
not bones) and every splat also gets its own colour curve over time, so shading and sheen change with the motion.

Options compared (all on one subject, same video, same canonical splat):
  A  bases, front video only
  B  bases, + "bullet-time" key orbits: HumanOrbit run on video frames, multi-view supervision at those times
  C  B + a free per-splat trajectory residual (hair, cloth) on top of the bases

    M=experiments/anim4d/modal_anim4d.py
    uv run modal run $M::main --stage canon     # 300k-splat canonical splat (L40S ~5 min)
    uv run modal run $M::main --stage video     # Wan 2.2 I2V from the orbit's own first frame (A100)
    uv run modal run $M::main --stage cut --clip <clip>
    uv run modal run $M::main --stage keys --clip <clip> --keys 40,60,80
    uv run modal run $M::main --stage fit --clip <clip> --opt A|B|C
Outputs: /vol/_anim/<clip>/..., downloaded to viewer/public/anim/<clip>-<opt>/.
"""
import json
import os
import re
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import modal_orbit as mo  # noqa: E402
import modal_splat as ms  # noqa: E402

app = modal.App("splat-people-anim4d")
SRC = ("modal_splat", "modal_orbit", "modal_anim4d")
wan_image = mo.wan22_image.env({"ANIM4D_REBUILD": "1"}).add_local_python_source(*SRC)
prep_image = ms.prep_image.pip_install("opencv-python-headless").add_local_python_source(*SRC)
fit_image = (ms.train2_image.add_local_file(Path(__file__).parent / "train4d.py", "/root/train4d.py")
             .add_local_python_source(*SRC))
BASE = "apose-w-body"         # the subject's full-body orbit scene + splat
CANON = "anim-canon"          # /vol/<BASE>/<CANON>: the same scene trained with fewer splats (web playback)
ANIM = Path("/vol/_anim")

PROMPTS = {
    "turn": "The woman slowly lowers her arms to her sides, shifts her weight onto one leg, turns her head a little "
            "to the side and smiles. Her ponytail sways gently. The camera is completely still and does not move. "
            "Plain grey studio backdrop, even soft lighting, full body in frame.",
    "talk": "Close-up portrait. The woman talks to the camera in a relaxed, friendly way, smiling, with small natural "
            "head movements, a slight nod and a blink. Her hair moves a little. The camera is completely still and "
            "does not move. Plain grey studio backdrop, even soft lighting.",
    "wave": "The woman sways her hips gently from side to side, then raises her right hand and waves at the camera, "
            "smiling. Her ponytail swings. The camera is completely still and does not move. Plain grey studio "
            "backdrop, even soft lighting, full body in frame.",
}


@app.function(image=fit_image, volumes={"/vol": ms.vol}, gpu="L40S", timeout=3600)
def canon(cap: int = 300_000, steps: int = 10000, base: str = BASE):
    BASE = base  # noqa: N806
    import subprocess

    ms.vol.reload()
    res = Path(f"/vol/{BASE}/{CANON}")
    subprocess.run(["rm", "-rf", str(res)])
    res.mkdir(parents=True)
    subprocess.run(["python", "/root/train_splat.py", "--scene", f"/vol/{BASE}/scene", "--result", str(res),
                    "--steps", str(steps), "--cap", str(cap)], check=True)
    ms.vol.commit()
    return json.loads((res / "metrics.json").read_text())["eval"][-1]["all"]


# the Wan image only when a video is made (ANIM4D_VIDEO=1): Modal can refuse to resolve it, and every function of the
# app is created at launch
def _video_fn(f):
    if not os.environ.get("ANIM4D_VIDEO"):
        return f
    return app.function(image=wan_image, volumes={"/models": mo.models, "/vol": ms.vol}, gpu="A100-80GB",
                        memory=196608, timeout=2 * 3600)(f)


@_video_fn
def video(clips: list, frames: int = 81, seed: int = 0, base: str = BASE):
    """Wan 2.2 I2V A14B + Lightning (4 steps), no motion LoRA, from the orbit's first frame (same framing as the
    canonical splat's front camera) -> /vol/_anim/<clip>/video/NNN.png + clip.mp4."""
    import imageio
    import numpy as np
    import torch
    from diffusers import WanImageToVideoPipeline
    from PIL import Image

    ms.vol.reload()
    pipe = WanImageToVideoPipeline.from_pretrained(mo.WAN22, torch_dtype=torch.bfloat16)
    repo, hi, lo = mo.LIGHTNING
    d = f"{mo.W22_LORAS}/{repo.split('/')[1]}"
    pipe.load_lora_weights(d, weight_name=hi, adapter_name="lightning")
    pipe.load_lora_weights(d, weight_name=lo, adapter_name="lightning_2", load_into_transformer_2=True)
    pipe.set_adapters(["lightning", "lightning_2"], adapter_weights=[1.0, 1.0])
    pipe.enable_model_cpu_offload()
    first = sorted((Path(f"/vol/{base}/scene/images")).iterdir())[0]
    img = Image.open(first).convert("RGB")
    w, h = img.size
    assert w % 16 == 0 and h % 16 == 0, img.size
    for clip in clips:
        out = pipe(image=img, prompt=PROMPTS[clip.split("-")[0]], negative_prompt=mo.NEGATIVE, height=h, width=w,
                   num_frames=frames, num_inference_steps=4, guidance_scale=1.0, guidance_scale_2=1.0,
                   generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
        vid = [(np.clip(f, 0, 1) * 255).round().astype(np.uint8) for f in out]
        vd = ANIM / clip / "video"
        vd.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(vid):
            imageio.imwrite(vd / f"{i:03d}.png", f)
        imageio.mimwrite(ANIM / clip / "clip.mp4", vid, fps=16, quality=9)
        print(f"{clip}: {len(vid)} frames {w}x{h} from {first.name}")
    ms.vol.commit()


@app.function(image=prep_image, volumes={"/vol": ms.vol}, cpu=4, memory=8192, timeout=1800)
def cut(clip: str, files: list):
    """BiRefNet straight-alpha cut-outs (as modal_splat.cutout_png) of video frames -> /vol/_anim/<clip>/rgba."""
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    ms.vol.reload()
    vd, rd = ANIM / clip / "video", ANIM / clip / "rgba"
    rd.mkdir(exist_ok=True)
    session = new_session("birefnet-general")
    for f in files:
        img = Image.open(vd / f).convert("RGB")
        a = np.asarray(remove(img, session=session, only_mask=True), np.float32)[..., None] / 255
        c = np.asarray(img, np.float32)
        bg = np.median(c[a[..., 0] < 0.02], axis=0) if (a < 0.02).any() else np.full(3, 128, np.float32)
        fg = np.where(a > 0.98, c, (c - bg * (1 - a)) / np.maximum(a, 0.1))
        rgba = np.concatenate([np.clip(fg, 0, 255), a * 255], -1).round().astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(rd / f)
    ms.vol.commit()


@app.function(image=prep_image, volumes={"/vol": ms.vol}, timeout=6 * 3600)
def keys(clip: str, ks: list):
    """Key orbits: video frame k -> /_humanorbit_in/<clip>-k<k>.png -> HumanOrbit orbit + cameras + cut-outs + a
    static splat (the deployed splat-people `person` pipeline) -> /vol/<clip>-k<k>/scene."""
    import shutil

    ms.vol.reload()
    names = []
    for k in ks:
        n = f"{clip}-k{k:03d}"
        shutil.copy(ANIM / clip / "video" / f"{k:03d}.png", f"/vol/_humanorbit_in/{n}.png")
        names.append(n)
    ms.vol.commit()
    person = modal.Function.from_name("splat-people", "person")
    calls = [person.spawn(n, None) for n in names]
    return [c.get() for c in calls]


@app.function(image=prep_image, volumes={"/vol": ms.vol}, timeout=6 * 3600)
def keys_lite(clip: str, ks: list):
    """Key orbits without the static splat: HumanOrbit orbit + cameras (deployed splat-people-orbit `orbit`), then
    scene + cut-outs (deployed splat-people functions) -> /vol/<clip>-k<k>/scene. A marker ply lets train4d use it."""
    import shutil

    ms.vol.reload()
    names = []
    for k in ks:
        n = f"{clip}-k{k:03d}"
        shutil.copy(ANIM / clip / "video" / f"{k:03d}.png", f"/vol/_humanorbit_in/{n}.png")
        names.append(n)
    ms.vol.commit()
    orbit = modal.Function.from_name("splat-people-orbit", "orbit")
    for c in [orbit.spawn([n], True, 81, 50, 5.0, "", False, 921600) for n in names]:
        c.get()
    sfo = modal.Function.from_name("splat-people", "scene_from_orbit")
    cut_ = modal.Function.from_name("splat-people", "cutout_png")
    for n in names:
        files = sfo.remote(n, n)
        list(cut_.map([n] * len(range(0, len(files), 6)), [files[i:i + 6] for i in range(0, len(files), 6)]))
        ms.vol.reload()
        Path(f"/vol/{n}/scene/.orbit-ready").touch()  # train4d's "ready" marker
        ms.vol.commit()
    return names


@app.function(image=fit_image, volumes={"/vol": ms.vol}, gpu="L40S", timeout=3 * 3600)
def fit(clip: str, opt: str, ks: list, hold: int, steps: int = 6000, extra: str = "", base: str = BASE, label: str = ""):
    BASE = base  # noqa: N806
    import subprocess

    ms.vol.reload()
    out = ANIM / clip / f"fit-{label or opt}"
    out.mkdir(parents=True, exist_ok=False)
    use = [] if opt in ("A", "D") else [k for k in ks if k != hold]
    cmd = ["python", "/root/train4d.py", "--scene", f"/vol/{BASE}/scene", "--ckpt", f"/vol/{BASE}/{CANON}/ckpts/final.pt",
           "--clip", str(ANIM / clip), "--out", str(out), "--steps", str(steps),
           "--keys", ",".join(f"{k}:/vol/{clip}-k{k:03d}/scene" for k in use),
           "--eval-keys", ",".join(f"{k}:/vol/{clip}-k{k:03d}/scene" for k in ks),
           "--residual", "6" if opt == "C" else "0", *extra.split()]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    ms.vol.commit()
    return json.loads((out / "metrics.json").read_text())


def _get(remote: str, local: Path):
    local.parent.mkdir(parents=True, exist_ok=True)
    with open(local, "wb") as f:
        for chunk in ms.vol.read_file(remote):
            f.write(chunk)


@app.local_entrypoint()
def main(stage: str, clip: str = "", opt: str = "A", keylist: str = "40,60,80", hold: int = 60, steps: int = 6000,
         extra: str = "", base: str = BASE, label: str = ""):
    ks = [int(k) for k in keylist.split(",") if k]
    local = ROOT / "out" / "_anim"
    if stage == "canon":
        print(canon.remote(base=base))
    elif stage == "video":
        clips = clip.split(",") if clip else list(PROMPTS)
        video.remote(clips, base=base)
        for c in clips:
            _get(f"/_anim/{c}/clip.mp4", local / f"{c}.mp4")
        print(f"look at {local}")
    elif stage == "cut":
        files = [f"{i:03d}.png" for i in range(81)]
        list(cut.map([clip] * 9, [files[i::9] for i in range(9)]))
    elif stage == "keys-lite":
        print(keys_lite.remote(clip, ks))
    elif stage == "keys":
        print(keys.remote(clip, ks))
    elif stage == "fit":
        label = label or opt
        if not re.fullmatch(r"[\w-]+", clip) or not label.isalnum():
            raise ValueError("Use a clip name and an alphanumeric run label")
        dest = ROOT / "viewer" / "public" / "anim" / f"{clip}-{label}"
        if dest.exists():
            raise FileExistsError(f"{dest} already exists. Choose a fresh --label.")
        m = fit.remote(clip, opt, ks, hold, steps, extra, base, label)
        print(json.dumps(m.get("eval", m), indent=1))
        movie = dest.parent / f"{clip}.mp4"
        if not movie.exists():
            _get(f"/_anim/{clip}/clip.mp4", movie)
        for f in ("canon.ply", "anim.json", "anim.bin", "preview.mp4", "metrics.json"):
            _get(f"/_anim/{clip}/fit-{label}/{f}", dest / f)
        runs = sorted(p.parent.name for p in dest.parent.glob("*/anim.json"))
        (dest.parent / "index.json").write_text(json.dumps(runs) + "\n")
        print(f"-> {dest}")
    else:
        raise SystemExit(f"unknown stage {stage}")
