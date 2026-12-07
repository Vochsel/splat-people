"""Shrink splat PLY files for the viewer: drop the 45 higher-order colour coefficients when they are all zero
(one colour per splat, which is what the v2 trainer exports by default). 248 -> 68 bytes per splat.

    uv run pipeline/slim_ply.py                 # every file in viewer/public/splats
    uv run pipeline/slim_ply.py path/to/a.ply
"""
import sys
from pathlib import Path

import numpy as np


def slim(path: Path) -> str:
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                return "not a ply"
            header += line
        lines = header.decode().splitlines()
        n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        props = [l.split()[-1] for l in lines if l.startswith("property")]
        if n == 0 or not all(l.split()[1] == "float" for l in lines if l.startswith("property")):
            return "skipped"
        data = np.frombuffer(f.read(), dtype="<f4", count=n * len(props)).reshape(n, len(props))
    rest = [i for i, p in enumerate(props) if p.startswith("f_rest_")]
    if not rest:
        return "already slim"
    if np.abs(data[:, rest]).max() > 1e-6:
        return "kept (has view-dependent colour)"
    keep = [i for i, p in enumerate(props) if not p.startswith("f_rest_")]
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    head += "".join(f"property float {props[i]}\n" for i in keep) + "end_header\n"
    before = path.stat().st_size
    tmp = path.with_suffix(".ply.part")
    with open(tmp, "wb") as f:
        f.write(head.encode())
        f.write(np.ascontiguousarray(data[:, keep]).tobytes())
    tmp.replace(path)
    return f"{before / 1e6:.0f} MB -> {path.stat().st_size / 1e6:.0f} MB"


if __name__ == "__main__":
    files = [Path(a) for a in sys.argv[1:]] or sorted(Path("viewer/public/splats").glob("*.ply"))
    for p in files:
        print(f"{p.name}: {slim(p)}")
