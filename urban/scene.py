"""Scene format and Blender rendering for urban scenes.

A scene is plain JSON, so any renderer or engine can read it:

    {"meshes":    {"<key>": raw mesh, ...},                       # see urban.meshes
     "instances": [{"key": "<key>", "placement": {"x", "y", "rotation_deg", "scale"}}, ...],
     "ground":    [{"points": [[x, y], ...], "color": "#rrggbb", "z": 0.0, "role": "street"}, ...],
     "cameras":   {"street": {"location": [x, y, z], "target": [x, y, z]}},       # optional
                  # optional "flythrough": {"fps", "lens", "frames": [{"location", "target"}, ...]}
     "terrain":   [raw mesh, ...]}                                                # optional

Instances with the same key share one mesh in Blender (linked duplicates), so a town of thousands of
objects stays light. Ground polygons are streets, sidewalks, lawns, paths: flat at height "z" when their
points are [x, y], or with a height at every point when they are [x, y, z] (on terrain), in which case
"z" is a small layer offset added to each point. Optional keys, all absent on flat ground:

    placement "z"   height of the object's base (default 0)
    placement "tint", "wear"   per-instance colour offset [r, g, b] and extra weathering (textured towns)
    mesh "uvs"      one [u, v] per face corner, parallel to "faces" (metres; leaf cards 0-1)
    material "pbr"  a procedural material descriptor (pba.materials): pattern, scale_m, roughness,
                    metallic, accent, weathering, style; Workbench ignores it and uses "color"
    ground "pbr"    the same for a ground polygon, whose UVs are its plan x, y in metres
    "terrain"       raw meshes in world coordinates (the ground grid, retaining walls), drawn as they are
                    and left out of the camera framing
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "blender" / "build_scene.py"
VIEWS = ("aerial", "top", "street")
VIDEO_VIEWS = ("flythrough",)          # an animation: needs cameras["flythrough"] (urban.flythrough)
REQUIRED = {"verts", "faces", "face_materials", "materials"}


class BlenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    run_id: str
    out_dir: Path
    renders: dict[str, str]
    stats: dict


def _check_pbr(where, p):
    from pba.materials import PATTERNS

    if not isinstance(p, dict) or p.get("pattern") not in PATTERNS:
        raise ValueError(f"{where}: pbr pattern must be one of {list(PATTERNS)}, got {p.get('pattern') if isinstance(p, dict) else p!r}")
    for k, lo, hi in (("scale_m", 1e-3, 100.0), ("roughness", 0.0, 1.0), ("metallic", 0.0, 1.0), ("weathering", 0.0, 1.0)):
        v = p.get(k, lo)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{where}: pbr {k} must be a number from {lo} to {hi}, got {v!r}")


def _check_mesh(key, m):
    if not REQUIRED <= set(m):
        raise ValueError(f"mesh {key!r} needs verts, faces, face_materials and materials")
    if len(m["face_materials"]) != len(m["faces"]):
        raise ValueError(f"mesh {key!r}: one material index per face expected")
    if m["face_materials"] and max(m["face_materials"]) >= len(m["materials"]):
        raise ValueError(f"mesh {key!r}: material index out of range")
    if "uvs" in m:
        uvs = m["uvs"]
        if len(uvs) != len(m["faces"]) or any(len(u) != len(f) for u, f in zip(uvs, m["faces"])):
            raise ValueError(f"mesh {key!r}: uvs needs one [u, v] per face corner, in the order of faces")
        if not all(len(c) == 2 and math.isfinite(c[0]) and math.isfinite(c[1]) for u in uvs for c in u):
            raise ValueError(f"mesh {key!r}: a uv is not a pair of numbers")
    for mat in m["materials"]:
        if "pbr" in mat:
            _check_pbr(f"mesh {key!r} material {mat.get('role')!r}", mat["pbr"])


def scene_payload(meshes: dict[str, dict], instances: list[tuple[str, dict]], ground: list[dict] | None = None,
                  cameras: dict | None = None, terrain: list[dict] | None = None) -> dict:
    missing = {k for k, _ in instances} - set(meshes)
    if missing:
        raise ValueError(f"instances refer to unknown mesh keys: {sorted(missing)[:5]}")
    for key, m in meshes.items():
        _check_mesh(key, m)
    for g in ground or []:
        pts = g.get("points", [])
        if len(pts) < 3 or "color" not in g:
            raise ValueError("ground polygons need at least 3 points and a color")
        dims = {len(p) for p in pts}
        if len(dims) != 1 or dims - {2, 3}:
            raise ValueError(f"ground polygon {g.get('role', '')!r}: points must all be [x, y] or all be [x, y, z]")
        if dims == {3} and not all(math.isfinite(c) for p in pts for c in p):
            raise ValueError(f"ground polygon {g.get('role', '')!r}: a point height is not a number")
        if "pbr" in g:
            _check_pbr(f"ground polygon {g.get('role', '')!r}", g["pbr"])
    for k, p in instances:
        if "z" in p and not math.isfinite(p["z"]):
            raise ValueError(f"instance of {k!r}: placement z is not a number")
        if "tint" in p and not (len(p["tint"]) == 3 and all(math.isfinite(c) and abs(c) <= 0.5 for c in p["tint"])):
            raise ValueError(f"instance of {k!r}: placement tint must be three numbers from -0.5 to 0.5")
        if "wear" in p and not (math.isfinite(p["wear"]) and abs(p["wear"]) <= 1):
            raise ValueError(f"instance of {k!r}: placement wear must be a number from -1 to 1")
    if cameras and "flythrough" in cameras:
        from .flythrough import check_flight
        check_flight(cameras["flythrough"])
    for n, m in enumerate(terrain or []):
        _check_mesh(f"terrain {n}", m)
    used = {k for k, _ in instances}
    out = {
        "meshes": {k: m for k, m in meshes.items() if k in used},   # unused meshes are not sent to Blender
        "instances": [{"key": k, "placement": dict(p)} for k, p in instances],
        "ground": list(ground or []),
        "cameras": dict(cameras or {}),
    }
    if terrain:
        out["terrain"] = list(terrain)
    return out


def blender_executable() -> str:
    exe = os.environ.get("BLENDER_PATH", "blender")
    if shutil.which(exe) is None and not Path(exe).is_file():
        raise BlenderError(f"Blender executable {exe!r} not found. Install Blender 4.x or 5.x, or set BLENDER_PATH.")
    return exe


def render_scene(scene: dict, workspace: Path = Path("workspace"), views=("aerial", "top"), resolution: int = 1600,
                 engine: str = "WORKBENCH", run_id: str | None = None, save_blend: Path | None = None,
                 timeout_s: int = 600, samples: int | None = None, device: str = "cpu") -> RenderResult:
    """Render a scene payload in one headless Blender process. View "flythrough" renders the scene's
    flight (urban.flythrough) as PNG frames and flythrough.mp4; resolution is then the video's width.
    samples: Eevee / Cycles samples a pixel (Cycles then denoises); device "auto": Cycles on a GPU if any."""
    bad = [v for v in views if v not in VIEWS + VIDEO_VIEWS]
    if bad:
        raise ValueError(f"unknown views {bad}; choose from {list(VIEWS + VIDEO_VIEWS)}")
    if "flythrough" in views and "flythrough" not in (scene.get("cameras") or {}):
        raise ValueError('view "flythrough" needs a flight: set cameras["flythrough"] = urban.flythrough.flight_path(town, plan)')
    run_id = run_id or f"scene_{uuid.uuid4().hex[:8]}"
    out_dir = Path(workspace).resolve() / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir / "scene.json"
    scene_path.write_text(json.dumps(scene))
    cmd = [blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--",
           "--scene", str(scene_path), "--out-dir", str(out_dir), "--views", ",".join(views),
           "--resolution", str(resolution), "--engine", engine]
    if samples:
        cmd += ["--samples", str(int(samples))]
    if device != "cpu":
        cmd += ["--device", device]
    if save_blend:
        cmd += ["--save-blend", str(Path(save_blend).resolve())]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise BlenderError(f"Blender timed out after {timeout_s}s") from exc
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.exists():
        raise BlenderError(f"Blender failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout or '')[-2000:]}")
    stats = json.loads(stats_path.read_text())
    return RenderResult(run_id, out_dir, stats["renders"], stats)
