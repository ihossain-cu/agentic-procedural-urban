"""Builds and renders an urban scene inside Blender (run by urban.scene.render_scene).

    blender -b --factory-startup --python blender/build_scene.py -- \
        --scene scene.json --out-dir out/ --views aerial,top --resolution 1600 [--engine WORKBENCH] [--save-blend x.blend]

scene.json: {"meshes": {key: raw mesh}, "instances": [{"key", "placement"}], "ground": [polygons],
             "cameras": {"street": {"location": [x, y, z], "target": [x, y, z], "lens": 24}},  (optional)
             "terrain": [raw mesh in world coordinates]}                                   (optional)
View "flythrough" plays cameras["flythrough"] = {"fps", "lens", "frames": [{"location", "target"}, ...]}
(urban.flythrough) as an animated camera: it renders every frame to flythrough/0001.png ... and, with
ffmpeg on the PATH or Blender's own encoder, flythrough.mp4. The resolution is the video's width (16:9).
Every mesh is written once; instances are linked duplicates. Ground points are [x, y] (flat, at the
polygon's "z") or [x, y, z] (on terrain; "z" is then an offset); placement "z" is the base height
(default 0). Writes the renders and stats.json.
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbr_materials  # noqa: E402  (procedural materials for Eevee / Cycles; Workbench keeps flat colours)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--views", default="aerial,top")
    p.add_argument("--resolution", type=int, default=1600)
    p.add_argument("--engine", default="WORKBENCH", choices=["WORKBENCH", "EEVEE", "CYCLES"])
    p.add_argument("--save-blend", default=None)
    p.add_argument("--samples", type=int, default=None,
                   help="Eevee / Cycles samples a pixel (default: Cycles 64, Eevee Blender's own); Cycles denoises")
    p.add_argument("--device", default="cpu", choices=["cpu", "auto"],
                   help="Cycles: auto uses a GPU (OptiX, CUDA, HIP, Metal, oneAPI) when there is one")
    return p.parse_args(argv)


class Materials(pbr_materials.Materials):
    """One Blender material per (role, colour, pbr), shared by every object that uses it."""


def make_mesh(name, data, mats):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in data["verts"]], [], [tuple(f) for f in data["faces"]])
    pbr_materials.set_uvs(mesh, data.get("uvs"))
    for m in data["materials"]:
        mesh.materials.append(mats.entry(m))
    mesh.polygons.foreach_set("material_index", data["face_materials"])
    mesh.update()
    return mesh


def local_bbox(data):
    if data.get("bbox"):
        return data["bbox"]
    xs, ys, zs = zip(*data["verts"])
    return [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)]


def placed_bbox(box, pl):
    """Plan extent, top and base height of an instance."""
    x0, x1, y0, y1, _, z1 = box
    sc = pl.get("scale", 1.0)
    a = math.radians(pl.get("rotation_deg", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    px, py = pl.get("x", 0.0), pl.get("y", 0.0)
    pts = [(px + sc * (ca * x - sa * y), py + sc * (sa * x + ca * y)) for x in (x0, x1) for y in (y0, y1)]
    xs, ys = zip(*pts)
    pz = pl.get("z", 0.0)
    return min(xs), max(xs), min(ys), max(ys), pz + z1 * sc, pz


def add_ground(polys, mats, coll, separate=False):
    """Flat polygons as one mesh with a material per (role, colour); returns their 2-D extent. separate
    (Eevee / Cycles): lift each polygon by 0-3.5 mm by its index, so overlapping polygons on the same layer
    (two junction discs, say) are not coplanar; Cycles shades coplanar overlaps black. Workbench draws them
    as they are."""
    if not polys:
        return None
    verts, faces, fmat, mat_list, index = [], [], [], [], {}
    for poly in polys:
        pbr = poly.get("pbr")
        key = (poly.get("role", "ground"), poly["color"].lower(), tuple(sorted((pbr or {}).items())))
        if key not in index:
            index[key] = len(mat_list)
            mat_list.append(mats.get(key[0], key[1], pbr))
        base = len(verts)
        dz = poly.get("z", 0.0) + (0.0005 * (len(faces) % 8) if separate else 0.0)
        verts += [(p[0], p[1], (p[2] if len(p) > 2 else 0.0) + dz) for p in poly["points"]]
        faces.append(tuple(range(base, base + len(poly["points"]))))
        fmat.append(index[key])
    mesh = bpy.data.meshes.new("ground")
    mesh.from_pydata(verts, [], faces)
    if any("pbr" in p for p in polys):                 # textured: UVs are plan x, y in metres
        pbr_materials.set_uvs(mesh, [[(verts[i][0], verts[i][1]) for i in f] for f in faces])
    for m in mat_list:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", fmat)
    mesh.update()
    coll.objects.link(bpy.data.objects.new("ground", mesh))
    xs, ys = zip(*[(x, y) for x, y, _ in verts])
    return min(xs), max(xs), min(ys), max(ys)


def add_terrain(meshes, mats, coll):
    """Raw meshes in world coordinates (the ground grid, retaining walls), one object each."""
    for n, data in enumerate(meshes or []):
        mesh = make_mesh(f"terrain_{n}", data, mats)
        if (data.get("source") or {}).get("kind") == "terrain":       # the ground grid: smooth shading
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
            mesh.update()
        coll.objects.link(bpy.data.objects.new(f"terrain_{n}", mesh))


def set_world_color(scene, rgb):
    """Background colour for every engine: Workbench reads world.color, Eevee and Cycles the world's
    Background node (Blender 5 worlds have nodes by default, so world.color alone renders grey there)."""
    if scene.world is None:
        scene.world = bpy.data.worlds.new("world")
    scene.world.color = rgb
    nt = scene.world.node_tree
    bg = nt.nodes.get("Background") if nt is not None else None
    if bg is not None:
        bg.inputs["Color"].default_value = (*rgb, 1.0)
        bg.inputs["Strength"].default_value = 1.0


def make_camera(bounds, view, custom=None):
    x0, x1, y0, y1, top, base = bounds
    center = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (top + base) / 2))
    top_h = top - base                                # height of the objects above their lowest base
    cam_data = bpy.data.cameras.new(f"cam_{view}")
    cam = bpy.data.objects.new(f"cam_{view}", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    if view == "top":
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(x1 - x0, y1 - y0) * 1.02
        cam.location = Vector((center.x, center.y, top + 100.0))
    elif view == "aerial":
        az, el = math.radians(30), math.radians(40)
        cam_data.lens = 50.0
        radius = math.sqrt(((x1 - x0) / 2) ** 2 + ((y1 - y0) / 2) ** 2 + (top_h / 2) ** 2)
        dist = radius / math.sin(cam_data.angle / 2) * 1.02
        direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = center + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        cam_data.clip_start = max(1.0, 0.05 * dist)              # depth precision for thin ground layers
    elif view == "street":
        # eye level; the scene may say where (e.g. down the middle of a street), else from the south edge
        custom = custom or {}
        cam_data.lens = custom.get("lens", 32.0)
        cam_data.clip_start = 0.3
        cam.location = Vector(custom.get("location", (center.x, y0 + 2.0, 1.7)))
        target = Vector(custom.get("target", (center.x, center.y, 8.0)))
        target.z = cam.location.z                    # a level camera keeps the buildings' verticals straight,
        cam_data.shift_y = custom.get("shift", 0.08)  # and a small shift lowers the horizon a little: less road
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    else:
        raise ValueError(f"unknown view {view!r}")
    cam_data.clip_end = max(2000.0, 3 * (x1 - x0 + y1 - y0 + top_h))
    if view == "top":
        cam_data.clip_start = 1.0
    return cam


def make_flight_camera(flight):
    """An animated camera: one location and rotation key per frame (quaternions kept on one side, so the
    interpolation never spins the long way round)."""
    cam_data = bpy.data.cameras.new("cam_flythrough")
    cam = bpy.data.objects.new("cam_flythrough", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam_data.lens = flight.get("lens", 28.0)
    cam_data.clip_start = 0.5
    cam_data.clip_end = 6000.0
    cam.rotation_mode = "QUATERNION"
    prev = None
    for n, fr in enumerate(flight["frames"], start=1):
        loc, tgt = Vector(fr["location"]), Vector(fr["target"])
        q = (tgt - loc).to_track_quat("-Z", "Y")
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        prev = q
        cam.location = loc
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=n)
        cam.keyframe_insert("rotation_quaternion", frame=n)
    return cam


def encode_video(scene, frames_dir, n, fps, out):
    """flythrough.mp4 from the PNG frames: ffmpeg if it is on the PATH, else Blender's own encoder through
    the sequencer (no 3-D render again). Returns the path, or None if neither works."""
    import shutil
    import subprocess
    exe = shutil.which("ffmpeg")
    if exe:
        cmd = [exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frames_dir, "%04d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out]
        if subprocess.run(cmd).returncode == 0 and os.path.exists(out):
            return out
    try:
        vscene = bpy.data.scenes.new("encode")
        vscene.render.resolution_x, vscene.render.resolution_y = scene.render.resolution_x, scene.render.resolution_y
        vscene.render.resolution_percentage = 100
        vscene.render.fps = fps
        vscene.frame_start, vscene.frame_end = 1, n
        ed = vscene.sequence_editor_create()
        strips = ed.strips if hasattr(ed, "strips") else ed.sequences      # Blender 5 renamed sequences
        files = [f"{i:04d}.png" for i in range(1, n + 1)]
        strip = strips.new_image("frames", os.path.join(frames_dir, files[0]), 1, 1)
        for f in files[1:]:
            strip.elements.append(f)
        strip.frame_final_duration = n
        im = vscene.render.image_settings
        if hasattr(im, "media_type"):                  # Blender 5: images and videos are separate kinds
            im.media_type = "VIDEO"
        im.file_format = "FFMPEG"
        vscene.render.ffmpeg.format = "MPEG4"
        vscene.render.ffmpeg.codec = "H264"
        vscene.render.ffmpeg.constant_rate_factor = "HIGH"
        vscene.render.filepath = out
        vscene.render.use_sequencer = True
        _render_animation(vscene)
        for cand in (out, out + "0001-%04d.mp4" % n):
            if os.path.exists(cand):
                if cand != out:
                    os.replace(cand, out)
                return out
    except Exception as exc:                            # keep the frames; say why there is no video
        print(f"flythrough: no video encoder ({exc}); frames are in {frames_dir}")
    return None


def _render_animation(vscene):
    with bpy.context.temp_override(scene=vscene):
        bpy.ops.render.render(animation=True, scene=vscene.name)


def use_gpu(scene):
    """Cycles on the first GPU backend that has a device; returns its name, or "CPU"."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU"
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return backend
    return "CPU"


def setup_render(scene, engine, res, samples=None, device="cpu"):
    if engine == "WORKBENCH":
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "MATERIAL"
        try:
            shading.show_cavity = True
        except AttributeError:
            pass
    else:
        if engine == "EEVEE":
            for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
                try:
                    scene.render.engine = name
                    break
                except TypeError:
                    continue
            if samples:
                scene.eevee.taa_render_samples = samples
        else:
            scene.render.engine = "CYCLES"
            scene.cycles.samples = samples or 64
            if samples:
                scene.cycles.use_denoising = True
            if device == "auto":
                scene["device"] = use_gpu(scene)
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (math.radians(50), 0, math.radians(30))
        scene.collection.objects.link(sun)
        scene.world = bpy.data.worlds.new("world")
        set_world_color(scene, (0.8, 0.8, 0.8))
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass


def render_flight(scene, args, flight):
    """Every frame of the flight to PNG, then the video. Eye level and low flight see the horizon, so the
    background is sky, as in the street view."""
    n, fps = len(flight["frames"]), int(flight.get("fps", 24))
    scene.camera = make_flight_camera(flight)
    scene.frame_start, scene.frame_end = 1, n
    scene.render.fps = fps
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = 2 * round(args.resolution * 9 / 32)          # 16:9, even for the encoder
    if args.engine == "WORKBENCH":
        scene.display.shading.light = "STUDIO"
    scene.render.film_transparent = False
    set_world_color(scene, (0.52, 0.68, 0.86))
    frames_dir = os.path.abspath(os.path.join(args.out_dir, "flythrough"))
    os.makedirs(frames_dir, exist_ok=True)
    scene.render.image_settings.color_mode = "RGB"
    t = time.time()
    for f in range(1, n + 1):
        scene.frame_set(f)
        scene.render.filepath = os.path.join(frames_dir, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    t_frames = time.time() - t
    scene.render.image_settings.color_mode = "RGBA"
    out = encode_video(scene, frames_dir, n, fps, os.path.abspath(os.path.join(args.out_dir, "flythrough.mp4")))
    return {"frames": n, "fps": fps, "frames_dir": frames_dir, "video": out,
            "size": [scene.render.resolution_x, scene.render.resolution_y],
            "frame_seconds": round(t_frames / n, 3), "encode_seconds": round(time.time() - t - t_frames, 2)}


def main():
    args = parse_args()
    t0 = time.time()
    with open(args.scene) as fh:
        spec = json.load(fh)
    os.makedirs(args.out_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    coll = bpy.data.collections.new("urban")
    scene.collection.children.link(coll)
    mats = Materials()
    meshes = {k: make_mesh(f"mesh_{n}", d, mats) for n, (k, d) in enumerate(spec["meshes"].items())}
    boxes = {k: local_bbox(d) for k, d in spec["meshes"].items()}
    nfaces = {k: len(d["faces"]) for k, d in spec["meshes"].items()}

    bounds = [math.inf, -math.inf, math.inf, -math.inf, -math.inf, math.inf]
    ground = add_ground(spec.get("ground") or [], mats, coll, separate=args.engine != "WORKBENCH")   # framing follows the objects, not the countryside
    add_terrain(spec.get("terrain"), mats, coll)
    faces = 0
    for n, inst in enumerate(spec["instances"]):
        pl = inst.get("placement") or {}
        obj = bpy.data.objects.new(f"o{n}", meshes[inst["key"]])
        obj.location = (pl.get("x", 0.0), pl.get("y", 0.0), pl.get("z", 0.0))
        obj.rotation_euler = (0.0, 0.0, math.radians(pl.get("rotation_deg", 0.0)))
        sc = pl.get("scale", 1.0)
        obj.scale = (sc, sc, sc)
        if "tint" in pl:                               # per-instance variation, read by the shader
            obj["tint"] = [float(c) for c in pl["tint"]]
        if "wear" in pl:
            obj["wear"] = float(pl["wear"])
        coll.objects.link(obj)
        b = placed_bbox(boxes[inst["key"]], pl)
        bounds = [min(bounds[0], b[0]), max(bounds[1], b[1]), min(bounds[2], b[2]), max(bounds[3], b[3]),
                  max(bounds[4], b[4]), min(bounds[5], b[5])]
        faces += nfaces[inst["key"]]
    if not spec["instances"]:
        bounds[4:] = [0.0, 0.0]
        if ground:
            bounds[:4] = list(ground)
    pad = 0.06 * max(bounds[1] - bounds[0], bounds[3] - bounds[2])
    bounds = [bounds[0] - pad, bounds[1] + pad, bounds[2] - pad, bounds[3] + pad, bounds[4], bounds[5]]  # flat: base 0
    t_build = time.time() - t0

    setup_render(scene, args.engine, args.resolution, args.samples, args.device)
    t1 = time.time()
    renders = {}
    video = {}
    for view in [v.strip() for v in args.views.split(",") if v.strip()]:
        if view == "flythrough":
            flight = (spec.get("cameras") or {}).get("flythrough")
            if not flight:
                raise ValueError('view "flythrough" needs cameras["flythrough"] in the scene (urban.flythrough)')
            video = render_flight(scene, args, flight)
            renders[view] = video.get("video") or video["frames_dir"]
            continue
        scene.camera = make_camera(bounds, view, (spec.get("cameras") or {}).get(view))
        if args.engine == "WORKBENCH":                   # a map reads best in true, flat colours
            scene.display.shading.light = "FLAT" if view == "top" else "STUDIO"
        sky = view == "street"                           # at eye level, a sky instead of an empty background
        scene.render.film_transparent = not sky
        if sky:
            set_world_color(scene, (0.52, 0.68, 0.86))
        path = os.path.abspath(os.path.join(args.out_dir, f"{view}.png"))
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        renders[view] = path
    scene.render.resolution_x = scene.render.resolution_y = args.resolution
    t_render = time.time() - t1
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save_blend))
    with open(os.path.join(args.out_dir, "stats.json"), "w") as fh:
        json.dump({
            "renders": renders, "instances": len(spec["instances"]), "unique_meshes": len(meshes),
            "ground_polygons": len(spec.get("ground") or []), "objects": len(coll.objects),
            "faces_in_scene": faces, "materials": len(mats.cache),
            "extent_m": [round(bounds[1] - bounds[0], 1), round(bounds[3] - bounds[2], 1), round(bounds[4] - bounds[5], 1)],
            "terrain_meshes": len(spec.get("terrain") or []),
            "build_seconds": round(t_build, 2), "render_seconds": round(t_render, 2),
            "blender_version": bpy.app.version_string, "engine": scene.render.engine,
            **({"device": scene["device"]} if "device" in scene else {}),
            **({"flythrough": video} if video else {}),
        }, fh, indent=2)


if __name__ == "__main__":
    main()
