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
    p.add_argument("--collar", type=int, help="photo row where the head close-up hands over to the full body "
                                              "(default: estimated, 15%% of the way down the person)")
    p.add_argument("--area", type=int, default=921600,
                   help="pixels per orbit frame. 921600 (720p) was the sweet spot: larger scored worse")
    p.add_argument("--sh-degree", type=int, default=0,
                   help="0 = one colour per splat. Higher lets colour change with angle, which mostly paints the "
                        "frames' disagreements back in")
    p.add_argument("--no-deploy", action="store_true", help="the Modal apps are already deployed with this code")
    a = p.parse_args()

    out = ROOT / "out" / a.name
    out.mkdir(parents=True, exist_ok=True)
    front = out / "front.png"
    if a.front:
        Image.open(a.front).convert("RGB").save(front)
    elif not front.exists():
        if not a.prompt and not a.ref:
            p.error(f"give a prompt, --ref or --front (no {front} yet)")
        tmp = out / "front.download"
        used = images.generate(images.prompt_for(a.prompt or "Full-body photo of this person", a.pose), tmp,
                               a.backend, a.model, a.ref)
        Image.open(io.BytesIO(tmp.read_bytes())).convert("RGB").save(front)
        tmp.unlink()
        (out / "prompt.json").write_text(json.dumps({"prompt": a.prompt, "pose": a.pose, "model": used}, indent=1))
    if a.images_only:
        print(f"Check {front}, then: uv run pipeline/make.py {a.name}")
        return

    import modal
    import modal_splat as ms

    spec = None if a.single else tile_spec(a.name, front, out, a.collar)
    if spec:
        (out / "tiles.json").write_text(json.dumps(spec, indent=1))
    if not a.no_deploy:
        for f in ("modal_orbit.py", "modal_splat.py"):
            print(f"deploying {f}")
            subprocess.run(["uv", "run", "modal", "deploy", str(Path(__file__).parent / f)], check=True,
                           stdout=subprocess.DEVNULL)
    for f in ("metrics.json", "orbit.mp4"):
        (out / f).unlink(missing_ok=True)
    (out / "status.json").write_text(json.dumps({"step": "orbit", "state": "live", "message": "Started on Modal"}))
    with ms.vol.batch_upload(force=True) as b:
        b.put_file(out / "status.json", f"/{a.name}/status.json")  # never sync a previous run's "done"
        if spec:
            b.put_file(front, f"/_humanorbit_in/{spec['base']}.png")
            b.put_file(out / "tile_head.png", f"/_humanorbit_in/{spec['tiles'][0]['name']}.png")
        else:
            b.put_file(front, f"/_humanorbit_in/{a.name}.png")
    call = modal.Function.from_name("splat-people", "person").spawn(a.name, spec, a.area, True, a.sh_degree)
    (out / "run.json").write_text(json.dumps({"call": call.object_id, "spec": spec, "area": a.area,
                                              "sh_degree": a.sh_degree}, indent=1))
    print(f"started {a.name} on Modal ({call.object_id}). It runs without this computer.\n"
          f"  uv run pipeline/sync.py {a.name} --watch")


if __name__ == "__main__":
    main()
