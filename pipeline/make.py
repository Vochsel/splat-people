"""One person in, one Gaussian splat out.

    uv run pipeline/make.py alex "photo of a 35 year old man, short beard, navy overshirt"   # generate + start
    uv run pipeline/make.py alex "..." --images-only     # just the front image: check it before spending GPU
    uv run pipeline/make.py alex                         # then start from out/alex/front.png
    uv run pipeline/make.py alex --front my_photo.png    # or bring your own full-body photo
    uv run pipeline/make.py alex "..." --ref headshot.jpg --images-only   # or any photo of them: drawn full body
    uv run pipeline/sync.py --watch                      # pull progress and results

  1. front image   images.py: Vercel AI Gateway or fal (or your own photo)                    out/<name>/front.png
  2. orbits        Modal A100: HumanOrbit 720p 360 orbit + bundle-adjusted cameras, two in parallel: the whole
                   body, and a close-up of the top 40% of the photo (the head)
  3. splats        Modal L40S: cut-outs, then the trainer on each orbit (~6 min each, in parallel)
  4. merge         the head splat is aligned to the full-body one; below the collar the merge is the full-body
                   splat, above it the head close-up, cross-faded over a short band at the neck
                   -> viewer/public/splats/<name>.ply  (and <name>-body.ply: the single full-body orbit)

Why only the head: a close-up crop that cuts through the arms lets HumanOrbit move them during the orbit, and the
splat bakes every position in as ghost limbs. The full-body orbit holds the arms still. The head close-up is still
worth it: the face gets 720p to itself.

The Modal job runs on its own: close the laptop and `sync` later. --single skips the close-up (one orbit, one
splat: faster, softer face).
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
load_dotenv(ROOT / ".env")
import images  # noqa: E402

HEAD = 0.4  # the head close-up is the top 40% of the photo (it reaches past the shoulders; only the part above
            # the collar is used, the rest just gives the video model the context of a body)
BLEND = 80  # rows of a 1920-row photo over which the head fades into the full body


def collar_row(im: Image.Image) -> int:
    """About where the collar is: 15% of the way down the person (plain backdrop assumed, as the prompt asks)."""
    import numpy as np
    a = np.asarray(im.convert("RGB"), np.int16)
    bg = np.median(np.concatenate([a[:20, :20].reshape(-1, 3), a[:20, -20:].reshape(-1, 3)]), 0)
    rows = np.where((np.abs(a - bg).sum(-1) > 40).mean(1) > 0.01)[0]
    top, bottom = (rows[0], rows[-1]) if len(rows) else (0, a.shape[0])
    return int(top + 0.15 * (bottom - top))


def tile_spec(name: str, front: Path, out: Path, collar: int | None = None) -> dict:
    """Crop the head close-up out of the front image; returns the merge spec for modal_splat.merge_tiles."""
    im = Image.open(front).convert("RGB")
    w, h = im.size
    box = [0, 0, w, round(HEAD * h)]
    im.crop(box).save(out / "tile_head.png")
    c = collar if collar is not None else collar_row(im)
    half = round(BLEND * h / 1920 / 2)
    base = f"{name}-body"
    return {"base": base, "source": [w, h], "collar": c, "tiles": [
        {"name": f"{name}-head", "box": box, "span": [0, c + half]},
        {"name": base, "box": [0, 0, w, h], "span": [c - half, h]}]}


def make_front(name: str, prompt: str | None = None, pose: str | None = None, front: Path | None = None,
               ref: Path | None = None, backend: str | None = None, model: str | None = None,
               framing: str = "body") -> Path:
    """out/<name>/front.png: copied from `front`, or generated (from `prompt`, or drawn from the `ref` photo)."""
    out = ROOT / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "front.png"
    if front:
        Image.open(front).convert("RGB").save(dest)
        return dest
    tmp = out / "front.download"
    default = {"head": "Portrait photo of this person", "object": "Photo of this object"}.get(
        framing, "Full-body photo of this person")
    used = images.generate(images.prompt_for(prompt or default, pose, framing), tmp, backend, model, ref, framing)
    Image.open(io.BytesIO(tmp.read_bytes())).convert("RGB").save(dest)
    tmp.unlink()
    (out / "prompt.json").write_text(json.dumps({"prompt": prompt, "pose": pose, "framing": framing, "model": used},
                                                indent=1))
    return dest


def deploy():
    """Deploy both Modal apps with the current code."""
    for f in ("modal_orbit.py", "modal_splat.py"):
        print(f"deploying {f}")
        subprocess.run(["uv", "run", "modal", "deploy", str(Path(__file__).parent / f)], check=True,
                       stdout=subprocess.DEVNULL)


def start(name: str, single: bool = False, collar: int | None = None, area: int = 921600,
          sh_degree: int = 0, orbit_model: str = "humanorbit", subject: str = "person",
          face_detail: bool = True) -> str:
    """Upload out/<name>/front.png (and its head close-up) and spawn the end-to-end job on Modal.
    The apps must be deployed. Returns the Modal call id; progress lands in /<name>/status.json on the volume."""
    import modal
    import modal_splat as ms

    out = ROOT / "out" / name
    front = out / "front.png"
    spec = None if single else tile_spec(name, front, out, collar)
    if spec:
        (out / "tiles.json").write_text(json.dumps(spec, indent=1))
    for f in ("metrics.json", "orbit.mp4"):
        (out / f).unlink(missing_ok=True)
    (out / "status.json").write_text(json.dumps({"step": "orbit", "state": "live", "message": "Started on Modal"}))
    with ms.vol.batch_upload(force=True) as b:
        b.put_file(out / "status.json", f"/{name}/status.json")  # never sync a previous run's "done"
        if spec:
            b.put_file(front, f"/_humanorbit_in/{spec['base']}.png")
            b.put_file(out / "tile_head.png", f"/_humanorbit_in/{spec['tiles'][0]['name']}.png")
        else:
            b.put_file(front, f"/_humanorbit_in/{name}.png")
    options = {} if face_detail else {"face_detail": False}
    call = modal.Function.from_name("splat-people", "person").spawn(name, spec, area, True, sh_degree, False,
                                                                     orbit_model, subject, **options)
    (out / "run.json").write_text(json.dumps({"call": call.object_id, "spec": spec, "area": area,
                                              "sh_degree": sh_degree, "orbit_model": orbit_model,
                                              "subject": subject, "face_detail": face_detail}, indent=1))
    return call.object_id


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="a short id for this person, e.g. alex")
    p.add_argument("prompt", nargs="?", help="who to generate; the studio/A-pose style is added for you")
    p.add_argument("--pose", help="replace the default A-pose, e.g. 'he stands with his hands in his pockets'")
    p.add_argument("--front", type=Path, help="your own full-body photo instead of generating one")
    p.add_argument("--ref", type=Path, help="any photo of the person (a headshot is fine): an edit model draws them "
                                            "full body, in the prompt's clothes")
    p.add_argument("--backend", choices=["gateway", "fal"], help="image backend (default: whichever key is set)")
    p.add_argument("--model", help="image model id for that backend (default: GPT Image 2.6 Flare)")
    p.add_argument("--images-only", action="store_true", help="stop after the front image")
    p.add_argument("--single", action="store_true", help="one full-body orbit only, no head close-up")
    p.add_argument("--headshot", action="store_true", help="head and shoulders only: one orbit of a portrait "
                                                             "(implies --single)")
    p.add_argument("--collar", type=int, help="photo row where the head close-up hands over to the full body "
                                              "(default: estimated, 15%% of the way down the person)")
    p.add_argument("--area", type=int, default=921600,
                   help="pixels per orbit frame. 921600 (720p) was the sweet spot: larger scored worse")
    p.add_argument("--sh-degree", type=int, default=0,
                   help="0 = one colour per splat. Higher lets colour change with angle, which mostly paints the "
                        "frames' disagreements back in")
    p.add_argument("--orbit-model", default="humanorbit", choices=["humanorbit", "wan22-orbit", "wan22-rotate"],
                   help="what makes the orbit video: HumanOrbit (Wan 2.1), or Wan 2.2 with a camera-orbit or "
                        "turntable LoRA (needs `modal run pipeline/modal_orbit.py::fetch_wan22` once)")
    p.add_argument("--subject", default="person", help="what's in the photo, for the Wan 2.2 prompt (e.g. sneaker)")
    p.add_argument("--no-face-detail", action="store_true", help="skip source-image refinement on human splats")
    p.add_argument("--no-deploy", action="store_true", help="the Modal apps are already deployed with this code")
    a = p.parse_args()

    front = ROOT / "out" / a.name / "front.png"
    if a.front or not front.exists():
        if not (a.prompt or a.ref or a.front):
            p.error(f"give a prompt, --ref or --front (no {front} yet)")
        make_front(a.name, a.prompt, a.pose, a.front, a.ref, a.backend, a.model, "head" if a.headshot else "body")
    if a.images_only:
        print(f"Check {front}, then: uv run pipeline/make.py {a.name}")
        return
    if not a.no_deploy:
        deploy()
    call = start(a.name, a.single or a.headshot, a.collar, a.area, a.sh_degree, a.orbit_model, a.subject,
                 face_detail=not a.no_face_detail)
    print(f"started {a.name} on Modal ({call}). It runs without this computer.\n"
          f"  uv run pipeline/sync.py {a.name} --watch")


if __name__ == "__main__":
    main()
