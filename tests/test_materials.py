"""Textured towns: materials are optional, change nothing in the layout, and validate cleanly."""

import copy
import json
from pathlib import Path

import pytest

import flora
import pba
from urban.agent.prompts import PLANNER
from urban.generate import make_generated_town
from urban.materials import GROUND, ground_pbr
from urban.scene import scene_payload
from urban.spec import CitySpec, to_town_spec, validate_city

SMALL = {"radius": 220, "seed": 2}
TEX = {"style": "auto", "weathering": "lived_in"}


def town(extra=None):
    t, _ = make_generated_town(to_town_spec(CitySpec.model_validate({**SMALL, **(extra or {})})))
    return t


@pytest.fixture(scope="module")
def flat():
    return town()


@pytest.fixture(scope="module")
def textured():
    return town({"materials": TEX})


def _has(obj, key):
    return key in json.dumps(obj)


def test_flat_is_the_default(flat):
    assert CitySpec().materials.style == "flat"
    assert to_town_spec(CitySpec()).materials is None
    scene = flat.scene()
    for key in ('"pbr"', '"uvs"', '"tint"', '"wear"'):
        assert not _has(scene, key)


def test_materials_do_not_move_anything(flat, textured):
    assert [k for k, _ in flat.instances] == [k for k, _ in textured.instances]
    for (_, a), (_, b) in zip(flat.instances, textured.instances):
        assert {k: a[k] for k in a} == {k: b[k] for k in a}          # same x, y, rotation, scale, z
    for k, m in flat.meshes.items():
        t = textured.meshes[k]
        assert m["verts"] == t["verts"] and m["faces"] == t["faces"] and m["face_materials"] == t["face_materials"]
        assert [e["color"] for e in m["materials"]] == [e["color"] for e in t["materials"]]
    assert [g["points"] for g in flat.ground] == [g["points"] for g in textured.ground]
    assert [g["color"] for g in flat.ground] == [g["color"] for g in textured.ground]


def test_textured_town_has_uvs_materials_and_variation(textured):
    scene = textured.scene()                           # scene_payload validates everything
    for key, m in scene["meshes"].items():
        assert "uvs" in m and all("pbr" in e for e in m["materials"]), key
    assert all(-0.5 <= c <= 0.5 for _, p in textured.instances for c in p["tint"])
    assert all(-1 <= p["wear"] <= 1 for _, p in textured.instances)
    roles = {g["role"] for g in scene["ground"] if "pbr" in g}
    assert {"street", "sidewalk"} & roles or {"local", "main"} & roles
    assert textured.stats["materials"] == TEX


def test_textured_town_is_deterministic(textured):
    again = town({"materials": TEX})
    assert json.dumps(again.scene(), sort_keys=True) == json.dumps(textured.scene(), sort_keys=True)


def test_styles_set_wall_materials():
    t = town({"materials": {"style": "brick", "weathering": "old"}})
    walls = {t.meshes[k]["materials"][0]["pbr"]["pattern"] for k in t.buildings if not k.startswith("mall")}
    assert walls == {"brick"}
    assert all(t.meshes[k]["materials"][0]["pbr"]["weathering"] == pytest.approx(0.65) for k in t.buildings)


def test_terrain_meshes_get_uvs():
    t = town({"terrain": {"kind": "rolling", "relief": "gentle"}, "materials": TEX})
    assert t.terrain
    for m in t.terrain:
        assert len(m["uvs"]) == len(m["faces"])
        assert any("pbr" in e for e in m["materials"])
    t.scene()


def test_ground_roles_have_known_patterns():
    for role in GROUND:
        assert ground_pbr(role, "#808080")["pattern"]
    assert ground_pbr("marking", "#ffffff") is None


def test_materials_validation_message():
    spec, errs = validate_city({"materials": {"style": "marble"}})
    assert spec is None and any(e.startswith("materials.style") for e in errs)


def test_scene_rejects_bad_textures(textured):
    base = textured.scene()
    key = next(iter(base["meshes"]))
    meshes = copy.deepcopy(base["meshes"])
    inst = [(i["key"], i["placement"]) for i in base["instances"]]
    bad = copy.deepcopy(meshes)
    bad[key]["uvs"] = bad[key]["uvs"][:-1]
    with pytest.raises(ValueError, match="one \\[u, v\\] per face corner"):
        scene_payload(bad, inst, base["ground"])
    bad = copy.deepcopy(meshes)
    bad[key]["materials"][0]["pbr"]["pattern"] = "marble"
    with pytest.raises(ValueError, match="pbr pattern"):
        scene_payload(bad, inst, base["ground"])
    bad_inst = [(k, {**p, "tint": [0, 0, 2]}) for k, p in inst[:1]] + inst[1:]
    with pytest.raises(ValueError, match="tint"):
        scene_payload(meshes, bad_inst, base["ground"])


def test_blender_material_modules_match():
    """blender/pbr_materials.py is the same file in all three repositories."""
    ours = (Path(__file__).resolve().parent.parent / "blender" / "pbr_materials.py").read_text()
    for pkg in (pba, flora):
        theirs = Path(pkg.__file__).resolve().parent.parent / "blender" / "pbr_materials.py"
        if not theirs.exists():
            pytest.skip(f"{pkg.__name__} is not an editable install next to this repository")
        assert theirs.read_text() == ours, f"{theirs} differs from this repository's copy"


def test_planner_knows_materials():
    assert "materials" in PLANNER and "style" in CitySpec.model_json_schema()["$defs"]["Materials"]["properties"]
