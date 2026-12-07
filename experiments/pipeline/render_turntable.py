"""Blender script: render a rigid 360-degree camera orbit of a GLB (the 3D proxy).

    blender -b -P pipeline/render_turntable.py -- in.glb out_dir [--frames 144] [--w 720] [--h 1280] [--focus body|head|combo] [--trans 48]
        [--start 180] [--flat]
        [--paint keyframes.json]   # project photoreal keyframes onto the proxy (see guide.py)

Writes out_dir/####.png and out_dir/cameras.json (exact camera poses, OpenCV convention).
Lighting is fixed in the world, so shading stays glued to the body as the camera moves.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("glb")
p.add_argument("out")
p.add_argument("--frames", type=int, default=144)
p.add_argument("--w", type=int, default=720)
p.add_argument("--h", type=int, default=1280)
p.add_argument("--elev", type=float, default=5.0, help="camera elevation in degrees")
p.add_argument("--trans", type=int, default=48,
               help="combo: frames of the dolly-out between the head and body orbits")
p.add_argument("--focus", choices=["body", "head", "combo"], default="body",
               help="head: tight orbit around head and shoulders, for a detail pass; "
                    "combo: head orbit, dolly out, body orbit in one shot (2*frames+trans)")
p.add_argument("--start", type=float, default=0.0,
               help="orbit start angle in degrees (0 = front, 180 = back of the head)")
p.add_argument("--flat", action="store_true",
               help="near-shadowless light: little directional shading for the recast to drift on")
p.add_argument("--paint", help="keyframes.json from guide.py: project these photos onto the mesh")
a = p.parse_args(argv)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.glb)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]

# matte: no gloss or specular, so no highlight slides over the body as the camera moves
for o in meshes:
    for slot in o.material_slots:
        if not slot.material or not slot.material.use_nodes:
            continue
        nt = slot.material.node_tree
        for n in nt.nodes:
            if n.type != "BSDF_PRINCIPLED":
                continue
            for name, val in (("Roughness", 1.0), ("Metallic", 0.0), ("Specular IOR Level", 0.0),
                              ("Coat Weight", 0.0), ("Sheen Weight", 0.0)):
                if name in n.inputs:
                    for l in list(n.inputs[name].links):
                        nt.links.remove(l)
                    n.inputs[name].default_value = val


def _project(nt, k):
    """Shader nodes: world position -> this keyframe's image UV (pinhole camera, OpenCV c2w)."""
    import numpy as np

    w2c = np.linalg.inv(np.array(k["c2w"]))
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    comps = []
    for r in range(3):
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        nt.links.new(geo.outputs["Position"], dot.inputs[0])
        dot.inputs[1].default_value = tuple(float(x) for x in w2c[r, :3])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        nt.links.new(dot.outputs["Value"], add.inputs[0])
        add.inputs[1].default_value = float(w2c[r, 3])
        comps.append(add.outputs[0])

    def ndc(c, f, cc, size, flip):
        d = nt.nodes.new("ShaderNodeMath")
        d.operation = "DIVIDE"
        nt.links.new(c, d.inputs[0])
        nt.links.new(comps[2], d.inputs[1])
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = "MULTIPLY_ADD"  # (x/z) * f/size + cc/size
        nt.links.new(d.outputs[0], m.inputs[0])
        m.inputs[1].default_value = (-f if flip else f) / size
        m.inputs[2].default_value = (1 - cc / size) if flip else cc / size
        return m.outputs[0]

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ndc(comps[0], k["fx"], k["cx"], k["w"], False), comb.inputs["X"])
    nt.links.new(ndc(comps[1], k["fy"], k["cy"], k["h"], True), comb.inputs["Y"])
    return comb.outputs["Vector"]


def paint(keys_path):
    """Project keyframe photos onto every mesh: per-keyframe UV map from its camera, per-vertex
    weight = visible from that camera * facing^4 * inside the photo's silhouette. Shown unlit
    (emission), since the photos already carry the lighting."""
    import numpy as np
    from mathutils.bvhtree import BVHTree

    keys = json.load(open(keys_path))
    deps = bpy.context.evaluated_depsgraph_get()
    imgs, masks = [], []
    for k in keys:
        imgs.append(bpy.data.images.load(k["image"]))
        mimg = bpy.data.images.load(k["image"].replace(".png", "_mask.png"))
        px = np.empty(mimg.size[0] * mimg.size[1] * 4, np.float32)
        mimg.pixels.foreach_get(px)
        masks.append(px.reshape(mimg.size[1], mimg.size[0], 4)[::-1, :, 0] > 0.5)  # top row first
    for o in meshes:
        me = o.data
        mw = np.array(o.matrix_world)
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        nr = np.empty(n * 3)
        me.vertices.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3)
        wco = co @ mw[:3, :3].T + mw[:3, 3]
        wn = nr @ np.linalg.inv(mw[:3, :3])
        wn /= np.linalg.norm(wn, axis=1, keepdims=True) + 1e-12
        li = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", li)
        bvh = BVHTree.FromObject(o, deps)
        inv = np.linalg.inv(mw)
        eps = 1e-3 * height
        raw = []
        for ki, k in enumerate(keys):
            c2w = np.array(k["c2w"])
            w2c = np.linalg.inv(c2w)
            pc = wco @ w2c[:3, :3].T + w2c[:3, 3]
            u = (k["fx"] * pc[:, 0] / pc[:, 2] + k["cx"])
            v = (k["fy"] * pc[:, 1] / pc[:, 2] + k["cy"])
            to_cam = c2w[:3, 3] - wco
            dist = np.linalg.norm(to_cam, axis=1)
            to_cam /= dist[:, None]
            facing = np.clip((wn * to_cam).sum(1), 0, 1)
            inside = (pc[:, 2] > 0) & (u >= 0) & (u < k["w"]) & (v >= 0) & (v < k["h"])
            sil = np.zeros(n, bool)
            sil[inside] = masks[ki][v[inside].astype(int), u[inside].astype(int)]
            w = facing * sil
            # occlusion: ray from the vertex (local space) toward the camera
            cam_l = inv[:3, :3] @ c2w[:3, 3] + inv[:3, 3]
            for vi in np.nonzero(w > 0.01)[0]:
                d = Vector(cam_l - co[vi])
                L = d.length
                d.normalize()
                hit = bvh.ray_cast(Vector(co[vi]) + d * eps, d, L)
                if hit[0] is not None:
                    w[vi] = 0
            raw.append(np.where(w > 0, w + k.get("bias", 0.0), 0.0))
        # nearly winner-take-all: blending two generated views ghosts the face (their eyes and
        # nose never land on exactly the same 3D spot), so blend only within ~3 deg of a seam
        raw = np.stack(raw)
        best = raw.max(0)
        ws = np.where(raw > 0, np.exp(40 * (raw - best[None])), 0.0)
        for ki, w in enumerate(ws):
            attr = me.attributes.new(f"w{ki}", "FLOAT", "POINT")
            attr.data.foreach_set("value", w.astype(np.float32))
            print(f"paint {o.name} key {ki}: {int((w > 0.5).sum())} vertices")
        for slot in o.material_slots:
            mat = slot.material
            nt = mat.node_tree
            out_node = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
            bsdf_link = out_node.inputs["Surface"].links[0]
            bsdf_out = bsdf_link.from_socket
            sum_c = sum_w = None
            for ki in range(len(keys)):
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image, tex.extension, tex.interpolation = imgs[ki], "EXTEND", "Cubic"
                nt.links.new(_project(nt, keys[ki]), tex.inputs["Vector"])
                at = nt.nodes.new("ShaderNodeAttribute")
                at.attribute_name = f"w{ki}"
                mul = nt.nodes.new("ShaderNodeVectorMath")
                mul.operation = "SCALE"
                nt.links.new(tex.outputs["Color"], mul.inputs[0])
                nt.links.new(at.outputs["Fac"], mul.inputs["Scale"])
                if sum_c is None:
                    sum_c, sum_w = mul.outputs[0], at.outputs["Fac"]
                else:
                    ac = nt.nodes.new("ShaderNodeVectorMath")
                    ac.operation = "ADD"
                    nt.links.new(sum_c, ac.inputs[0])
                    nt.links.new(mul.outputs[0], ac.inputs[1])
                    aw = nt.nodes.new("ShaderNodeMath")
                    aw.operation = "ADD"
                    nt.links.new(sum_w, aw.inputs[0])
                    nt.links.new(at.outputs["Fac"], aw.inputs[1])
                    sum_c, sum_w = ac.outputs[0], aw.outputs[0]
            mx = nt.nodes.new("ShaderNodeMath")
            mx.operation = "MAXIMUM"
            nt.links.new(sum_w, mx.inputs[0])
            mx.inputs[1].default_value = 1e-4
            div = nt.nodes.new("ShaderNodeMath")
            div.operation = "DIVIDE"
            div.inputs[0].default_value = 1.0
            nt.links.new(mx.outputs[0], div.inputs[1])
            col = nt.nodes.new("ShaderNodeVectorMath")
            col.operation = "SCALE"
            nt.links.new(sum_c, col.inputs[0])
            nt.links.new(div.outputs[0], col.inputs["Scale"])
            em = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(col.outputs[0], em.inputs["Color"])
            cov = nt.nodes.new("ShaderNodeMath")
            cov.operation = "MULTIPLY"
            cov.use_clamp = True
            nt.links.new(sum_w, cov.inputs[0])
            cov.inputs[1].default_value = 30.0
            mix = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(cov.outputs[0], mix.inputs["Fac"])
            nt.links.new(bsdf_out, mix.inputs[1])
            nt.links.new(em.outputs["Emission"], mix.inputs[2])
            nt.links.new(mix.outputs[0], out_node.inputs["Surface"])

# bounds of the whole model
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center = (lo + hi) / 2
height = hi.z - lo.z
frame_h, depth = height, hi.y - lo.y  # what must fit in frame, and its depth
body_view = (center.copy(), frame_h, depth)
if a.focus in ("head", "combo"):
    # head + neck + top of shoulders: the top ~25% of the body
    top = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
    top = [p for p in top if p.z > hi.z - 0.16 * height]
    cx = sum(p.x for p in top) / len(top)
    cy = sum(p.y for p in top) / len(top)
    frame_h = 0.25 * height
    center = Vector((cx, cy, hi.z - frame_h / 2 + 0.01 * height))
    depth = max(p.y for p in top) - min(p.y for p in top)

if a.paint:
    paint(a.paint)

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = a.w, a.h
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.frame_start, scene.frame_end = 1, a.frames

# soft, even studio light: bright grey world + a large soft key from the front-top.
# Lights are placed from the full-body bounds so both passes are lit identically.
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.86, 0.86, 0.87, 1)
bg.inputs[1].default_value = 0.9 if a.flat else 0.8  # 1.15 blew the backdrop to white
key = bpy.data.lights.new("key", "AREA")
key.energy, key.size = (35 if a.flat else 80) * height**2, 3 * height
key_obj = bpy.data.objects.new("key", key)
key_obj.location = (lo + hi) / 2 + Vector((0, -2.5 * height, 1.5 * height))
key_obj.rotation_euler = (math.radians(55), 0, 0)
scene.collection.objects.link(key_obj)

# camera: framed so the full body fits vertically with margin
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 50
cam_data.sensor_fit = "VERTICAL"
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
vfov = 2 * math.atan(cam_data.sensor_height / 2 / cam_data.lens)


def framing(c, fh, d):
    return c, (fh * 1.15 / 2) / math.tan(vfov / 2) + d / 2


center, dist = framing(center, frame_h, depth)
elev = math.radians(a.elev)
n_total = a.frames
if a.focus == "combo":
    # one continuous shot: head orbit, dolly out while still turning, body orbit.
    # One recast of one video keeps identity, eyes and colour consistent across head and body.
    head_c, head_d = center, dist
    body_c, body_d = framing(*body_view)
    n_total = 2 * a.frames + a.trans
    scene.frame_end = n_total

cams = []
for i in range(n_total):
    # 0 = front (-Y in Blender after glTF import)
    t = math.radians(a.start) + 2 * math.pi * i / a.frames
    if a.focus == "combo":
        s = min(max((i - a.frames + 1) / (a.trans + 1), 0.0), 1.0)
        s = s * s * (3 - 2 * s)  # smoothstep: ease in and out of the dolly
        center = head_c.lerp(body_c, s)
        dist = head_d + (body_d - head_d) * s
    pos = center + Vector((
        -math.sin(t) * dist * math.cos(elev),
        -math.cos(t) * dist * math.cos(elev),
        dist * math.sin(elev),
    ))
    cam.location = pos
    direction = center - pos
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    scene.frame_set(i + 1)
    scene.render.filepath = str(out / f"{i:04d}.png")
    bpy.ops.render.render(write_still=True)
    # camera-to-world in OpenCV convention (x right, y down, z forward)
    m = cam.matrix_world.copy()
    c2w = [[m[r][0], -m[r][1], -m[r][2], m[r][3]] for r in range(3)] + [[0, 0, 0, 1]]
    cams.append({"file": f"{i:04d}.png", "c2w": c2w})

fy = (a.h / 2) / math.tan(vfov / 2)
json.dump({"w": a.w, "h": a.h, "fx": fy, "fy": fy, "cx": a.w / 2, "cy": a.h / 2, "focus": a.focus,
           "frames": cams},
          open(out / "cameras.json", "w"), indent=1)
print(f"rendered {n_total} frames -> {out}")
