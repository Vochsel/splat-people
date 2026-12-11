# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Drop backdrop-coloured fringe splats: bright, grey splats whose neighbourhood is mostly dark (a hair edge).

    uv run pipeline/dehalo.py viewer/public/splats/sitting.ply out.ply [lum_min 0.5] [sat_max 0.12] [nb_max 0.38]

The grey studio backdrop bleeds into the outermost splats of dark hair as a pale halo. A splat is dropped when it is
brighter than lum_min, greyer than sat_max, and the median brightness of its 24 nearest neighbours is below nb_max
(three passes, so a halo a few splats thick goes). Light clothing keeps its splats because its neighbours are light
too. 0.36 0.14 0.34 is a stronger setting that worked on dark hair. Rig (rig.py) after this, not before: the skin
weights are per splat."""
import numpy as np, sys
from scipy.spatial import cKDTree
src, dst = sys.argv[1], sys.argv[2]
lum_min = float(sys.argv[3]) if len(sys.argv)>3 else 0.5; sat_max = float(sys.argv[4]) if len(sys.argv)>4 else 0.12; nb_max = float(sys.argv[5]) if len(sys.argv)>5 else 0.38
raw = open(src,'rb').read(); i = raw.index(b'end_header\n')+11
hdr = raw[:i].decode(); n = int(hdr.split('element vertex ')[1].split()[0])
props = [l.split()[-1] for l in hdr.splitlines() if l.startswith('property')]
a = np.frombuffer(raw[i:], dtype=np.float32).reshape(n, len(props)).copy()
c = np.clip(0.5 + 0.28209479 * a[:, 3:6], 0, 1); lum = c.mean(1); sat = c.max(1) - c.min(1)
op = 1/(1+np.exp(-a[:,6]))
tree = cKDTree(a[:, :3])
keep = np.ones(n, bool)
for it in range(3):
    cand = np.where(keep & (lum > lum_min) & (sat < sat_max))[0]
    idx = np.where(keep)[0]; t = cKDTree(a[idx, :3])
    _, nb = t.query(a[cand, :3], k=24)
    nl = np.median(lum[idx[nb]], axis=1)
    drop = cand[nl < nb_max]
    keep[drop] = False
    print(f"pass {it}: candidates {len(cand)}, dropped {len(drop)}")
out = a[keep]
hdr2 = hdr.replace(f'element vertex {n}', f'element vertex {len(out)}')
open(dst,'wb').write(hdr2.encode() + out.tobytes())
print(f"{n} -> {len(out)}")
