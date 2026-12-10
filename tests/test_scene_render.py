"""The Blender runner's plumbing, with a stand-in Blender (the real script runs only inside Blender)."""

import json
import py_compile
import stat
import sys
from pathlib import Path

import pytest

from urban.scene import SCRIPT, BlenderError, render_scene, scene_payload
from tests.test_urban import box_mesh

FAKE = '''#!{python}
import json, os, sys
args = sys.argv[sys.argv.index("--") + 1:]
opt = dict(zip(args[::2], args[1::2]))
scene = json.load(open(opt["--scene"]))
if os.environ.get("FAKE_BLENDER_FAIL"):
    sys.exit("boom")
views = opt["--views"].split(",")
renders = {{v: os.path.join(opt["--out-dir"], v + ".png") for v in views}}
json.dump({{"renders": renders, "instances": len(scene["instances"]), "unique_meshes": len(scene["meshes"]),
           "script": sys.argv[sys.argv.index("--python") + 1]}}, open(os.path.join(opt["--out-dir"], "stats.json"), "w"))
'''


@pytest.fixture
def fake_blender(tmp_path, monkeypatch):
    exe = tmp_path / "blender"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("BLENDER_PATH", str(exe))
    return exe


def test_blender_script_compiles():
    py_compile.compile(str(SCRIPT), doraise=True)


def test_render_scene_runs_blender_with_the_scene(fake_blender, tmp_path):
    scene = scene_payload({"a": box_mesh(), "unused": box_mesh()}, [("a", {"x": 1.0}), ("a", {"x": 9.0, "scale": 0.5})])
    res = render_scene(scene, tmp_path / "ws", views=("aerial", "street"), run_id="t1")
    assert res.stats["instances"] == 2 and res.stats["unique_meshes"] == 1      # unused meshes are dropped
    assert set(res.renders) == {"aerial", "street"} and Path(res.stats["script"]) == SCRIPT
    assert json.loads((res.out_dir / "scene.json").read_text()) == scene


def test_render_scene_errors(fake_blender, tmp_path, monkeypatch):
    scene = scene_payload({"a": box_mesh()}, [("a", {})])
    with pytest.raises(ValueError, match="unknown views"):
        render_scene(scene, tmp_path, views=("front",))
    monkeypatch.setenv("FAKE_BLENDER_FAIL", "1")
    with pytest.raises(BlenderError, match="boom"):
        render_scene(scene, tmp_path)
    monkeypatch.setenv("BLENDER_PATH", str(tmp_path / "no-blender-here"))
    with pytest.raises(BlenderError, match="not found"):
        render_scene(scene, tmp_path)
