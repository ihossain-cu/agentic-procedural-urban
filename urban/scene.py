"""Scene format and Blender rendering for urban scenes.

A scene is plain JSON, so any renderer or engine can read it:

    {"meshes":    {"<key>": raw mesh, ...},                       # see urban.meshes
     "instances": [{"key": "<key>", "placement": {"x", "y", "rotation_deg", "scale"}}, ...],
     "ground":    [{"points": [[x, y], ...], "color": "#rrggbb", "z": 0.0, "role": "street"}, ...],
     "cameras":   {"street": {"location": [x, y, z], "target": [x, y, z]}}}       # optional

Instances with the same key share one mesh in Blender (linked duplicates), so a town of thousands of
objects stays light. Ground polygons are flat: streets, sidewalks, lawns, paths.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "blender" / "build_scene.py"
VIEWS = ("aerial", "top", "street")
REQUIRED = {"verts", "faces", "face_materials", "materials"}


class BlenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    run_id: str
    out_dir: Path
    renders: dict[str, str]
    stats: dict


def scene_payload(meshes: dict[str, dict], instances: list[tuple[str, dict]], ground: list[dict] | None = None,
                  cameras: dict | None = None) -> dict:
    missing = {k for k, _ in instances} - set(meshes)
    if missing:
        raise ValueError(f"instances refer to unknown mesh keys: {sorted(missing)[:5]}")
    for key, m in meshes.items():
        if not REQUIRED <= set(m):
            raise ValueError(f"mesh {key!r} needs verts, faces, face_materials and materials")
        if len(m["face_materials"]) != len(m["faces"]):
            raise ValueError(f"mesh {key!r}: one material index per face expected")
        if m["face_materials"] and max(m["face_materials"]) >= len(m["materials"]):
            raise ValueError(f"mesh {key!r}: material index out of range")
    for g in ground or []:
        if len(g.get("points", [])) < 3 or "color" not in g:
            raise ValueError("ground polygons need at least 3 points and a color")
    used = {k for k, _ in instances}
    return {
        "meshes": {k: m for k, m in meshes.items() if k in used},   # unused meshes are not sent to Blender
        "instances": [{"key": k, "placement": dict(p)} for k, p in instances],
        "ground": list(ground or []),
        "cameras": dict(cameras or {}),
    }


def blender_executable() -> str:
    exe = os.environ.get("BLENDER_PATH", "blender")
    if shutil.which(exe) is None and not Path(exe).is_file():
        raise BlenderError(f"Blender executable {exe!r} not found. Install Blender 4.x or 5.x, or set BLENDER_PATH.")
    return exe


def render_scene(scene: dict, workspace: Path = Path("workspace"), views=("aerial", "top"), resolution: int = 1600,
                 engine: str = "WORKBENCH", run_id: str | None = None, save_blend: Path | None = None,
                 timeout_s: int = 600) -> RenderResult:
    """Render a scene payload in one headless Blender process."""
    bad = [v for v in views if v not in VIEWS]
    if bad:
        raise ValueError(f"unknown views {bad}; choose from {list(VIEWS)}")
    run_id = run_id or f"scene_{uuid.uuid4().hex[:8]}"
    out_dir = Path(workspace).resolve() / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir / "scene.json"
    scene_path.write_text(json.dumps(scene))
    cmd = [blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--",
           "--scene", str(scene_path), "--out-dir", str(out_dir), "--views", ",".join(views),
           "--resolution", str(resolution), "--engine", engine]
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
