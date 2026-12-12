"""Pull progress and results of runs started with make.py.

    uv run pipeline/sync.py                  # every unfinished run in out/
    uv run pipeline/sync.py alex --watch     # keep syncing until it is done (safe to interrupt)

Copies out/<name>/status.json (the viewer's runs page reads it), the orbit video, held-out scores and renders,
and the splat(s) into viewer/public/splats/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import modal_splat as ms  # noqa: E402


def pull(remote: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with open(tmp, "wb") as f:
            for chunk in ms.vol.read_file(remote):
                f.write(chunk)
    except Exception:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    return True


def score(m: dict) -> str:
    ev = m["eval"][-1]["all"]
    return f"held-out PSNR {ev['psnr']:.1f}, LPIPS {ev['lpips']:.3f}, sharpness {ev['sharp']:.2f}"


def sync(name: str) -> bool:
    """True once the run has finished (done or failed) and everything is local."""
    out = ROOT / "out" / name
    if not pull(f"/{name}/status.json", out / "status.json"):
        return False
    st = json.loads((out / "status.json").read_text())
    spec = json.loads((out / "run.json").read_text()).get("spec")
    body = spec["base"] if spec else name
    if not (out / "orbit.mp4").exists():
        pull(f"/_humanorbit/{body}/orbit/results_original.mp4", out / "orbit.mp4")
    if st["state"] == "error":
        print(f"{name}: {st['message']}")
        return True
    if st["state"] != "done":
        print(f"{name}: {st['step']} - {st['message']}")
        return False
    if not (out / "metrics.json").exists():
        for e in ms.vol.listdir(f"/{body}/gsplat2/eval"):
            pull(e.path, out / "eval" / Path(e.path).name)
        ms.fetch_result(name, portrait=st.get("portraitDetail", False))
        if spec:  # the plain full-body splat too, to compare
            ms.fetch_result(body)
        pull(f"/{name}/metrics_all.json", out / "metrics.json")
    m = json.loads((out / "metrics.json").read_text())
    print(f"{name}: done. full-body orbit: {score(m[body])}")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    names = a.names or [d.parent.name for d in sorted((ROOT / "out").glob("*/run.json"))
                        if not (d.parent / "metrics.json").exists()]
    while True:
        left = [n for n in names if not sync(n)]
        if not a.watch or not left:
            break
        names = left
        time.sleep(30)


if __name__ == "__main__":
    main()
