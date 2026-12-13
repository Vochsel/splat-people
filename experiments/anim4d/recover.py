"""Recover saved train4d exports and paired source movies from another checkout."""
import argparse
import filecmp
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def validate(run):
    meta = json.loads((run / "anim.json").read_text())
    json.loads((run / "metrics.json").read_text())
    n = meta["N"]
    planes = (3 * (meta["rp"] + meta["rc"]) + 3) // 4
    if (meta["skinBytes"] != n * 8 or meta["planes"] != planes or
            (run / "anim.bin").stat().st_size != n * 8 * (1 + planes) or
            len(meta["frames"]) != meta["T"] or not all(len(v) == 7 * meta["K"] for v in meta["frames"])):
        raise ValueError(f"Inconsistent animation dimensions in {run}")
    ply = run / "canon.ply"
    with ply.open("rb") as stream:
        header, sep, _ = stream.read(4096).partition(b"end_header\n")
    if (not sep or f"element vertex {n}\n".encode() not in header or
            ply.stat().st_size != len(header) + len(sep) + 14 * 4 * n):
        raise ValueError(f"Unexpected canonical PLY in {run}")


def recover(source, dest):
    pairs = {}
    for file in sorted((source / "viewer/public/anim").glob("*/anim.json")):
        run = file.parent
        clip, sep, variant = run.name.rpartition("-")
        if not sep or not re.fullmatch(r"[\w-]+", clip) or not variant.isalnum():
            raise ValueError(run.name)
        validate(run)
        for name in ("anim.json", "anim.bin", "canon.ply", "metrics.json", "preview.mp4"):
            pairs[dest / run.name / name] = run / name
        movie = f"{clip}.mp4"
        original = run.parent / movie
        pairs[dest / movie] = original if original.is_file() else source / "out/_anim" / movie
    if not pairs:
        raise ValueError(f"No animated exports found in {source}")
    for target, src in pairs.items():
        if not src.stat().st_size:
            raise ValueError(src)
        if target.exists() and not filecmp.cmp(src, target, shallow=False):
            raise FileExistsError(target)
    for target, src in pairs.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out)
    runs = sorted(p.parent.name for p in dest.glob("*/anim.json"))
    (dest / "index.json").write_text(json.dumps(runs) + "\n")
    print(", ".join(runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    recover(parser.parse_args().checkout, ROOT / "viewer/public/anim")
