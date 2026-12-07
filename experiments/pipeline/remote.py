"""Run the new route (image -> HumanOrbit orbit -> splat) entirely on Modal. Once started, the job does not need
this computer: close the laptop, lose the network, come back later and sync.

    uv run pipeline/remote.py start zoe --front path/to/front.png       # or reuse out/zoe/front.png
    uv run pipeline/remote.py start zoe --area 1566720 --sh-degree 2    # bigger frames, view-dependent colour
    uv run pipeline/remote.py sync                 # pull status + finished results for every started run
    uv run pipeline/remote.py sync zoe --watch     # keep syncing until it is done (safe to interrupt)

start deploys both Modal apps (so the job runs the code as it is now), uploads the image and returns at once.
sync copies progress to out/<name>/status.json (the runs page), the orbit video, scores, and the splat.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import modal  # noqa: E402
import modal_splat as ms  # noqa: E402

HERE = Path(__file__).parent
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
s = sub.add_parser("start")
s.add_argument("name")
s.add_argument("--front", type=Path, help="front image (default: out/<name>/front.png)")
s.add_argument("--area", type=int, default=921600, help="pixels per orbit frame (921600 = 720p, 1566720 = larger)")
s.add_argument("--full", action="store_true", help="HumanOrbit full sampler instead of the 4-step fast mode")
s.add_argument("--keep-bg", action="store_true", help="the image is on a flat backdrop: keep it, no cut-out")
s.add_argument("--up", type=float, default=1, help="SeedVR2 upscale factor for the orbit, e.g. 1.5 (1 = off)")
s.add_argument("--sh-degree", type=int, default=0)
s.add_argument("--robust", type=float, default=0.0,
               help="ghost removal: ignore this percent of person pixels that disagree most with a first splat (try 8)")
s.add_argument("--skip-orbit", action="store_true", help="the orbit already exists on Modal: only make the splat")
s.add_argument("--src", default="", help="train a variant from another run's orbit (no new orbit is generated)")
s.add_argument("--no-deploy", action="store_true")
m = sub.add_parser("merge", help="align finished close-up orbits to a full-body orbit and train one splat")
m.add_argument("name")
m.add_argument("--spec", type=Path, help="tiles.json (default: out/<name>/tiles.json)")
m.add_argument("--steps", type=int, default=15000)
m.add_argument("--cap", type=int, default=1_500_000)
y = sub.add_parser("sync")
y.add_argument("names", nargs="*")
y.add_argument("--watch", action="store_true")
a = p.parse_args()


def pull(remote, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in ms.vol.read_file(remote):
            f.write(chunk)
    tmp.replace(dest)


def sync(name) -> bool:
    """Returns True when the run has finished (done or failed) and everything is local."""
    out = Path("out") / name
    try:
        pull(f"/{name}/status.json", out / "status.json")
    except Exception:
        return False  # not started writing yet
    st = json.loads((out / "status.json").read_text())
    if not (out / "orbit.mp4").exists():
        try:
            src = json.loads((out / "remote.json").read_text())["args"].get("src") or name
            pull(f"/_humanorbit/{src}/orbit/results_original.mp4", out / "orbit.mp4")
        except Exception:
            pass
    if not (out / "orbit_up.mp4").exists():
        try:
            pull(f"/{name}/orbit_up.mp4", out / "orbit_up.mp4")
        except Exception:
            (out / "orbit_up.mp4.part").unlink(missing_ok=True)
    if st["state"] == "error":
        print(f"{name}: {st['message']}")
        return True
    if st["state"] != "done":
        print(f"{name}: {st['step']} - {st['message']}")
        return False
    if not (out / "metrics.json").exists():
        for e in ms.vol.listdir(f"/{name}/gsplat2/eval"):
            pull(e.path, out / "eval" / Path(e.path).name)
        ms.fetch_result(name)
        pull(f"/{name}/gsplat2/metrics.json", out / "metrics.json")
    ev = json.loads((out / "metrics.json").read_text())["eval"][-1]["all"]
    print(f"{name}: done. held-out PSNR {ev['psnr']:.1f}, LPIPS {ev['lpips']:.3f}, sharpness {ev['sharp']:.2f}")
    return True


if a.cmd == "merge":
    out = Path("out") / a.name
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((a.spec or out / "tiles.json").read_text())
    for f in ("modal_orbit.py", "modal_splat.py"):
        subprocess.run(["uv", "run", "modal", "deploy", str(HERE / f)], check=True, stdout=subprocess.DEVNULL)
    (out / "metrics.json").unlink(missing_ok=True)
    call = modal.Function.from_name("splat-people", "merge_tiles").spawn(a.name, spec, a.steps, a.cap)
    (out / "remote.json").write_text(json.dumps({"call": call.object_id, "args": {"src": spec["base"]}}, indent=1))
    (out / "status.json").write_text(json.dumps({"step": "train", "state": "live", "message": "Started on Modal"}))
    (out / "v2v.json").write_text(json.dumps({"model": "HumanOrbit", "label": f"HumanOrbit, {len(spec['tiles'])} close-up orbits merged"}))
    src = Path("out") / spec["base"] / "front.png"
    if src.exists():
        shutil.copy(src, out / "front.png")
    print(f"started merge {a.name} on Modal ({call.object_id})\n  uv run pipeline/remote.py sync {a.name} --watch")
elif a.cmd == "start":
    out = Path("out") / a.name
    out.mkdir(parents=True, exist_ok=True)
    front = out / "front.png"
    if a.front:
        shutil.copy(a.front, front)
    if a.src:
        a.skip_orbit = True
        if (Path("out") / a.src / "front.png").exists() and not front.exists():
            shutil.copy(Path("out") / a.src / "front.png", front)
    if not front.exists() and not a.skip_orbit:
        p.error(f"no front image: pass --front or put one at {front}")
    if not a.no_deploy:
        for f in ("modal_orbit.py", "modal_splat.py"):
            subprocess.run(["uv", "run", "modal", "deploy", str(HERE / f)], check=True, stdout=subprocess.DEVNULL)
    for f in ("metrics.json", "orbit.mp4", "orbit_up.mp4"):
        (out / f).unlink(missing_ok=True)
    if not a.skip_orbit:
        with ms.vol.batch_upload(force=True) as b:
            b.put_file(front, f"/_humanorbit_in/{a.name}.png")
    call = modal.Function.from_name("splat-people", "e2e").spawn(
        a.name, a.area, not a.full, a.keep_bg, a.up, a.sh_degree, 10000, 1_000_000, a.skip_orbit, a.src, a.robust)
    (out / "remote.json").write_text(json.dumps({"call": call.object_id, "args": vars(a) | {"front": str(a.front)}}, indent=1))
    (out / "status.json").write_text(json.dumps({"step": "recast", "state": "live", "message": "Started on Modal"}))
    (out / "v2v.json").write_text(json.dumps({"model": "HumanOrbit", "label": f"HumanOrbit ({a.area:,} px per frame)"}))
    print(f"started {a.name} on Modal ({call.object_id}). It runs without this computer.\n"
          f"  uv run pipeline/remote.py sync {a.name} --watch")
else:
    names = a.names or [d.parent.name for d in sorted(Path("out").glob("*/remote.json"))
                        if not (d.parent / "metrics.json").exists()]
    while True:
        left = [n for n in names if not sync(n)]
        if not a.watch or not left:
            break
        names = left
        time.sleep(30)
