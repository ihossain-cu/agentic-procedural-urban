"""Placement, the demonstration town and the scene payload. Plants are stand-in boxes here, so these
tests need agentic-procedural-buildings (pba) but not agentic-procedural-plants (flora)."""

import itertools
import json
import math
import random

import pytest

from pba.spec import sample_spec
from urban.meshes import building_mesh, material_color
from urban.scene import scene_payload
from urban.town import EDGES, TownSettings, make_town, place_buildings, plan_view, rotated_rect
from urban.vegetation import in_rect, point_in_polygon, poisson_disk, street_trees

SPECIES = ("maple", "oak", "birch", "poplar", "pine", "willow", "shrub")


def box_mesh(radius=3.0, height=8.0, color="#3a6b2a"):
    r = radius
    verts = [[x, y, z] for z in (0.0, height) for x, y in ((-r, -r), (r, -r), (r, r), (-r, r))]
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return {"verts": verts, "faces": faces, "face_materials": [0] + [1] * 5,
            "materials": [{"role": "bark", "color": "#5b4636"}, {"role": "leaf", "color": color},
                          {"role": "leaf_alt", "color": color}],
            "bbox": [-r, r, -r, r, 0.0, height], "radius": r}


FAKE_PLANTS = {f"{sp}_{k}": box_mesh(1.0 if sp == "shrub" else 3.5) for sp in SPECIES for k in range(2)}


def test_poisson_disk_spacing_polygon_and_avoidance():
    poly = [(0, 0), (60, 0), (60, 40), (0, 40)]
    hole = (20.0, 30.0, 10.0, 20.0)
    pts = poisson_disk(poly, 5.0, random.Random(1), avoid=[hole], margin=1.0)
    assert len(pts) > 40
    assert all(point_in_polygon(x, y, poly) and not in_rect(x, y, hole, 1.0) for x, y in pts)
    assert min(math.dist(a, b) for a, b in itertools.combinations(pts, 2)) >= 5.0 - 1e-9
    tri = [(0, 0), (50, 0), (0, 50)]
    assert all(x + y <= 50 for x, y in poisson_disk(tri, 4.0, random.Random(2)))


def test_street_trees_rows():
    row = street_trees((0, 0), (100, 0), offset=8.0, spacing=10.0, keys=["oak_0"], rng=random.Random(0),
                       end_gap=12.0, jitter=0.0)
    ys = sorted({p["y"] for _, p in row})
    assert ys == [-8.0, 8.0]
    xs = sorted(p["x"] for _, p in row if p["y"] == 8.0)
    assert len(xs) == 8 and xs[0] >= 12.0 and xs[-1] <= 88.0
    assert all(b - a == pytest.approx(10.0) for a, b in zip(xs, xs[1:]))
    assert street_trees((0, 0), (20, 0), 8.0, 10.0, ["oak_0"], random.Random(0), end_gap=12.0) == []


def test_buildings_face_the_street_and_do_not_overlap():
    rng = random.Random(3)
    local = {f"b{k}": tuple(building_mesh(sample_spec(rng))["bbox"][:4]) for k in range(8)}
    lot = (0.0, 83.0, 0.0, 83.0)
    placed = place_buildings(lot, local, random.Random(4), setback=1.0)
    assert len(placed) >= 6
    assert {p["rotation_deg"] for _, p, _ in placed} == set(EDGES.values())
    for _, _, r in placed:
        assert lot[0] - 1e-6 <= r[0] and r[1] <= lot[1] + 1e-6 and lot[2] - 1e-6 <= r[2] and r[3] <= lot[3] + 1e-6
    for (_, _, a), (_, _, b) in itertools.combinations(placed, 2):
        assert a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
    # the front (local -y) of a south-edge building is the side nearest the street
    for key, p, r in placed:
        if p["rotation_deg"] == 0.0:
            assert r[2] == pytest.approx(lot[2] + 1.0)


def test_rotated_rect():
    assert rotated_rect((-2, 2, -1, 1), 90.0) == pytest.approx((-1, 1, -2, 2))
    assert rotated_rect((-2, 2, -1, 1), 0.0, 10, 5) == pytest.approx((8, 12, 4, 6))


@pytest.fixture(scope="module")
def town():
    return make_town(TownSettings(blocks=(3, 2), parks=1, building_types=6, seed=5), plants=FAKE_PLANTS)


def test_town_layout_is_consistent(town):
    st = town.stats
    assert st["buildings"] >= 20 and st["street trees"] > 50 and st["park trees"] > 10 and st["courtyard plants"] > 0
    assert st["instances"] == len(town.instances) == st["buildings"] + st["plants"]
    assert all(k in town.meshes for k, _ in town.instances)
    assert set(town.buildings) <= set(town.meshes)
    # no plant stands inside a building footprint
    for k, p in town.instances:
        if k not in town.buildings:
            assert not any(in_rect(p["x"], p["y"], r) for _, r in town.footprints), (k, p)
    # buildings do not overlap
    for (_, a), (_, b) in itertools.combinations(town.footprints, 2):
        assert a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
    # every plant is inside the town
    x0, x1, y0, y1 = town.extent
    assert all(x0 <= p["x"] <= x1 and y0 <= p["y"] <= y1 for _, p in town.instances)
    assert {g["role"] for g in town.ground} == {"street", "sidewalk", "yard", "lawn", "path"}


def test_town_is_deterministic(town):
    again = make_town(TownSettings(blocks=(3, 2), parks=1, building_types=6, seed=5), plants=FAKE_PLANTS)
    assert again.instances == town.instances and again.ground == town.ground


def test_one_species_per_street(town):
    by_street = {}
    for k, p in town.instances:
        sp = k.rsplit("_", 1)[0]
        if k not in town.buildings and sp in ("maple", "oak", "birch", "poplar"):
            on_sidewalk = not any(in_rect(p["x"], p["y"], g_rect, -0.01) for g_rect in _lots(town))
            if on_sidewalk:
                by_street.setdefault(sp, 0)
                by_street[sp] += 1
    assert len(by_street) >= 3


def _lots(town):
    out = []
    for g in town.ground:
        if g["role"] in ("yard", "lawn"):
            xs, ys = zip(*g["points"])
            out.append((min(xs), max(xs), min(ys), max(ys)))
    return out


def test_scene_payload_mixes_buildings_and_plants(town):
    scene = town.scene()
    used = {k for k, _ in town.instances}
    assert set(scene["meshes"]) == used and any(k.startswith("bld") for k in used) and any(k.startswith("oak") for k in used)
    assert any("scale" in i["placement"] for i in scene["instances"])
    assert scene["cameras"]["street"]["location"][2] == pytest.approx(1.7)
    json.dumps(scene)
    with pytest.raises(ValueError, match="unknown mesh keys"):
        scene_payload(town.meshes, [("nope", {})])
    with pytest.raises(ValueError, match="needs verts"):
        scene_payload({"bad": {"verts": []}}, [])
    bad = {**box_mesh(), "face_materials": [0] * 5}
    with pytest.raises(ValueError, match="one material index per face"):
        scene_payload({"b": bad}, [])
    with pytest.raises(ValueError, match="out of range"):
        scene_payload({"b": {**box_mesh(), "face_materials": [7] * 6}}, [])
    with pytest.raises(ValueError, match="ground"):
        scene_payload({}, [], [{"points": [[0, 0], [1, 0]], "color": "#000000"}])


def test_building_mesh_is_a_plain_mesh():
    spec = sample_spec(random.Random(8))
    m = building_mesh(spec)
    assert len(m["faces"]) == len(m["face_materials"]) > 50
    assert [x["role"] for x in m["materials"]][:2] == ["wall", "window"]
    assert material_color(m, "wall") == spec.palette.wall and material_color(m, "nope", "#123456") == "#123456"
    x0, x1, y0, y1, z0, z1 = m["bbox"]
    assert x0 < 0 < x1 and y0 < 0 < y1 and z0 >= -1e-6 and z1 > 3
    json.dumps(m)


def test_plan_view(town, tmp_path):
    from PIL import Image
    img = Image.open(plan_view(town, tmp_path / "plan.png", size=400))
    assert img.size == (400, 400)
    assert len(img.getcolors(maxcolors=1_000_000)) > 6


def test_real_plants_from_flora():
    pytest.importorskip("flora")
    from urban.meshes import plant_meshes
    from urban.vegetation import keys_by_species
    meshes = plant_meshes({"oak": 2, "pine": 1}, seed=3)
    assert keys_by_species(meshes) == {"oak": ["oak_0", "oak_1"], "pine": ["pine_0"]}
    assert all(m["source"] == {**m["source"], "generator": "flora", "kind": "plant"} for m in meshes.values())
    assert all(len(m["faces"]) < 3000 for m in meshes.values())
    scene_payload(meshes, [("oak_0", {"x": 1.0, "scale": 0.9})])
