"""Waterfronts: the harbour street along the shore, the quay or promenade, its wall, and towns without one
unchanged. Stand-in plants, so no flora needed."""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from urban.generate import make_generated_town
from urban.geom2d import point_in_polygon, polyline_buffer
from urban.materials import ground_pbr
from urban.spec import CitySpec, River, Terrain, Waterfront, to_town_spec, validate_city
from urban.terrain import SEA, SINK, plane_fit
from urban.waterfront import LAYOUT, QUAY_TOP
from tests.test_urban import FAKE_PLANTS

DATA = Path(__file__).parent / "data" / "terrain_scene_sha256.json"
SIGS = Path(__file__).parent / "data" / "terrain_scene_signature.json"
CASES = {
    "coastal_south_0": dict(seed=0, terrain=Terrain(kind="coastal", coast="south")),
    "coastal_east_3": dict(seed=3, terrain=Terrain(kind="coastal", coast="east")),
    "coastal_south_steep_5": dict(seed=5, terrain=Terrain(kind="coastal", coast="south", relief="steep")),
    "coastal_west_noriver_2": dict(seed=2, terrain=Terrain(kind="coastal", coast="west"), river=River(present=False)),
    "hill_town_1": dict(seed=1, terrain=Terrain(kind="hill_town")),
    "valley_4": dict(seed=4, terrain=Terrain(kind="valley")),
}


def scene_hash(town) -> str:
    return hashlib.sha256(json.dumps(town.scene(), sort_keys=True).encode()).hexdigest()


def signature(town) -> dict:
    """What the scene holds, summed: counts of every kind of thing, and coordinate sums rounded to 0.1 m.
    It survives floats that differ in the last bit between machines (numpy, scipy or libm builds), which
    change the exact hash, but not a changed layout, a moved building or a reshaped ground."""
    sc = town.scene()
    roles: dict = {}
    pts = []
    for g in sc["ground"]:
        roles[g["role"]] = roles.get(g["role"], 0) + 1
        pts += [[p[0], p[1], (p[2] if len(p) == 3 else 0.0) + g["z"]] for p in g["points"]]
    keys: dict = {}
    for i in sc["instances"]:
        keys[i["key"]] = keys.get(i["key"], 0) + 1
    inst = np.array([[i["placement"]["x"], i["placement"]["y"], i["placement"].get("z", 0.0)] for i in sc["instances"]])
    terrain = [(m["source"]["kind"], len(m["faces"]), np.array(m["verts"], dtype=float).sum(0)) for m in sc.get("terrain", [])]
    r = lambda v: [round(float(x), 1) for x in v]
    return {"instances": keys, "ground_roles": roles,
            "instance_sum": r(inst.sum(0)) if len(inst) else [], "ground_sum": r(np.array(pts).sum(0)),
            "terrain": [[k, n, r(s)] for k, n, s in terrain]}


def _same_signature(a: dict, b: dict, tol: float = 0.5) -> bool:
    """Equal counts; sums within tol metres (a sum over thousands of 3-decimal values drifts a little)."""
    if a["instances"] != b["instances"] or a["ground_roles"] != b["ground_roles"] or len(a["terrain"]) != len(b["terrain"]):
        return False
    close = lambda u, v: len(u) == len(v) and all(abs(x - y) <= tol for x, y in zip(u, v))
    return (close(a["instance_sum"], b["instance_sum"]) and close(a["ground_sum"], b["ground_sum"])
            and all(x[:2] == y[:2] and close(x[2], y[2]) for x, y in zip(a["terrain"], b["terrain"])))


def make(**kw):
    spec = to_town_spec(CitySpec(**kw))
    town, parts = make_generated_town(spec, plants=FAKE_PLANTS)
    return town, parts, spec


def test_towns_without_a_waterfront_are_unchanged():
    """Terrain towns recorded before waterfronts existed (tests/data/terrain_scene_sha256.json). The three
    coastal towns with a river were re-recorded once, when river-bank strips stopped at the shore: that
    change removed only the 5-7 bank strips that lay out over the sea and nothing else. All six were
    re-recorded again when streets on terrain were cut into pieces on one smooth street surface (smooth
    junctions): more street polygons, slightly different street, sidewalk and plant heights near junctions,
    and the ground conformed under them; the layout, junction heights and instance positions in plan did not
    change. The exact hash holds on the machine that recorded it; elsewhere the last bit of a float can differ (another numpy,
    scipy or libm), so the scene's signature (counts and rounded coordinate sums) must match instead."""
    ref = json.loads(DATA.read_text())
    sigs = json.loads(SIGS.read_text())
    assert set(ref) == set(CASES) == set(sigs)
    for name, kw in CASES.items():
        assert CitySpec(**kw).waterfront.kind == "none" and to_town_spec(CitySpec(**kw)).waterfront is None
        town, _, _ = make(**kw)
        if scene_hash(town) != ref[name]:
            assert _same_signature(signature(town), sigs[name]), f"{name} changed"
        assert "waterfront" not in town.stats


def test_signature_tells_towns_apart(quay, plain):
    a, b = signature(quay[0]), signature(plain[0])
    assert _same_signature(a, a) and not _same_signature(a, b)


@pytest.fixture(scope="module")
def quay():
    return make(seed=0, terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind="quay"))


@pytest.fixture(scope="module")
def promenade():
    return make(seed=1, terrain=Terrain(kind="coastal", coast="east"), waterfront=Waterfront(kind="promenade"))


@pytest.fixture(scope="module")
def plain():
    return make(seed=0, terrain=Terrain(kind="coastal", coast="south"))


def _shore_to_lots(town, parts):
    """Median distance (m) from the shoreline inside the town to the nearest lot."""
    plan = parts["plan"]
    hf = plan.terrain[0]
    X, Y = hf.grid()
    edge = (hf.h >= SEA) & (np.roll(hf.h, 1, axis=0) < SEA)
    pts = np.c_[X[edge], Y[edge]]
    pts = pts[[point_in_polygon(x, y, plan.boundary) for x, y in pts]]
    lots = np.array([p for lot in parts["lots"] for p in lot.poly])
    return float(np.median(np.sqrt(((pts[:, None] - lots[None]) ** 2).sum(-1)).min(1)))


def test_the_town_reaches_the_sea(quay, plain):
    town, parts, _ = quay
    before = _shore_to_lots(*plain[:2])
    after = _shore_to_lots(town, parts)
    assert before > 90 and after < 45                       # 123 m and 32 m when written
    assert town.stats["lots"] > plain[0].stats["lots"]


@pytest.mark.parametrize("which", ["quay", "promenade"])
def test_harbour_street_runs_along_the_shore_and_nothing_is_built_seaward(which, request):
    town, parts, _ = request.getfixturevalue(which)
    plan = parts["plan"]
    wf = plan.waterfront
    g = plan.graph
    hf = plan.terrain[0]
    assert wf is not None and len(wf.street) >= 3
    for a, b in zip(wf.street, wf.street[1:]):              # a main road, on land, parallel to the shore
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        e = [k for k in g.edges_near(mid, mid, 1.0) if g.kind[k] == "main"]
        assert e, "the harbour street is in the street graph"
        if plan.river_polygon is None or not point_in_polygon(mid[0], mid[1], polyline_buffer(plan.river, 30.0)):
            assert hf(*mid) > SEA                             # on land, except where it bridges the river mouth
    d = LAYOUT[which]["edge"] + LAYOUT[which]["apron"] + 8.0
    for p, s in zip(wf.shore, wf.street):
        assert math.dist(p, s) == pytest.approx(d, abs=0.5)
    for n in g.adj:                                         # no street on the sea side of it
        if g.adj[n]:
            assert wf.distance_to_street(g.nodes[n]) < 0.6 or not wf.seaward(g.nodes[n])
    for lot in parts["lots"]:
        assert not any(wf.seaward(p) for p in lot.poly)
    st = town.stats["waterfront"]
    assert st["kind"] == which and st["harbour_street_km"] > 0.3


def test_main_roads_end_on_the_harbour_street(quay):
    town, parts, _ = quay
    plan = parts["plan"]
    wf, g = plan.waterfront, plan.graph
    on = [n for n in g.adj if g.adj[n] and wf.distance_to_street(g.nodes[n]) < 0.6]
    assert sum(1 for n in on if g.degree(n) >= 3) >= 3      # streets meet it
    ends = [n for n in g.adj if g.degree(n) == 1 and wf.distance_to_street(g.nodes[n]) < 40]
    assert not [n for n in ends if wf.distance_to_street(g.nodes[n]) > 0.6]   # none stop just short of it


@pytest.mark.parametrize("which", ["quay", "promenade"])
def test_quay_is_flat_across_at_street_height_and_above_the_sea(which, request):
    town, parts, _ = request.getfixturevalue(which)
    role = LAYOUT[which]["role"]
    pieces = [g for g in town.ground if g["role"] == role]
    assert len(pieces) >= 10
    for g in pieces:
        P = np.array(g["points"])
        assert P.shape == (4, 3) and np.isfinite(P).all()
        assert P[:, 2].min() >= SEA + QUAY_TOP - 0.05
        a, b, c = plane_fit(P)                               # (nearly) planar
        assert all(abs(a * x + b * y + c - z) < 0.02 for x, y, z in P)
        assert ground_pbr(role, g["color"]) is not None


def _wall_mesh(town):
    return next(m for m in town.terrain if m["source"]["kind"] in ("quay_wall", "sea_wall"))


@pytest.mark.parametrize("which", ["quay", "promenade"])
def test_wall_faces_are_valid_vertical_and_face_the_sea(which, request):
    town, parts, _ = request.getfixturevalue(which)
    wf = parts["plan"].waterfront
    m = _wall_mesh(town)
    assert m["source"]["kind"] == ("quay_wall" if which == "quay" else "sea_wall")
    V = np.array(m["verts"], dtype=float)
    assert np.isfinite(V).all()
    assert len(m["face_materials"]) == len(m["faces"]) and {r["role"] for r in m["materials"]} == {"wall", "coping"}
    stone = 0
    for f, mat in zip(m["faces"], m["face_materials"]):
        assert len(f) == 4 and max(f) < len(V)
        P = V[f]
        n = np.cross(P[1] - P[0], P[2] - P[0]) + np.cross(P[2] - P[0], P[3] - P[0])
        assert np.linalg.norm(n) > 1e-4                      # not degenerate
        n /= np.linalg.norm(n)
        if n[2] > 0.99:                                      # the coping's top
            continue
        assert abs(n[2]) < 1e-6                              # every other face is vertical
        mid = P.mean(0)
        if mat == 0:
            stone += 1
            assert wf.seaward((mid[0] + 40 * n[0], mid[1] + 40 * n[1]))      # out to sea
            assert P[:, 2].min() < SEA                       # founded under the water
            assert P[:, 2].max() >= SEA + QUAY_TOP
    assert stone >= 10


def test_quay_wall_stands_in_dredged_water(quay):
    town, parts, _ = quay
    hf = town.heightfield
    m = _wall_mesh(town)
    V = np.array(m["verts"])
    deep = 0
    for f, mat in zip(m["faces"], m["face_materials"]):
        if mat:
            continue
        P = V[f]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        n = n / np.linalg.norm(n)
        x, y = P[:, :2].mean(0) + 4.0 * n[:2]
        deep += hf(x, y) < SEA - 1.0
        assert P[:, 2].min() <= hf(x, y)                     # the wall reaches below the sea floor
    assert deep == sum(1 for k in m["face_materials"] if k == 0)


def test_ground_stays_under_the_quay(quay):
    town, _, _ = quay
    hf = town.heightfield
    for g in town.ground:
        if g["role"] != "quay":
            continue
        for x, y, z in g["points"]:
            assert hf(x, y) <= z - SINK + 1e-6


def test_promenade_has_a_sand_beach(promenade):
    town, _, _ = promenade
    ground = next(m for m in town.terrain if m["source"]["kind"] == "terrain")
    roles = [r["role"] for r in ground["materials"]]
    assert roles == ["country", "bank", "sand"]
    assert sum(1 for k in ground["face_materials"] if k == 2) > 50


def test_waterfront_town_is_deterministic_and_valid(quay):
    town, _, spec = quay
    again, _ = make_generated_town(spec, plants=FAKE_PLANTS)
    assert scene_hash(again) == scene_hash(town)
    sc = town.scene()                                        # passes the scene validation
    assert {"quay_wall", "sea", "terrain"} <= {m["source"]["kind"] for m in sc["terrain"]}


def test_textured_waterfront_gets_uvs_and_materials():
    town, _, _ = make(seed=0, terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind="quay"),
                      materials={"style": "stone"})
    m = _wall_mesh(town)
    assert len(m["uvs"]) == len(m["faces"])
    assert all(len(uv) == len(f) and all(math.isfinite(c) for p in uv for c in p) for uv, f in zip(m["uvs"], m["faces"]))
    assert all("pbr" in mat for mat in m["materials"])
    assert all("pbr" in g for g in town.ground if g["role"] == "quay")


def test_city_spec_waterfront_fields():
    assert CitySpec().waterfront.kind == "none"
    _, errs = validate_city({"waterfront": {"kind": "quay"}})
    assert errs and "needs a coast" in errs[0] and "set terrain.kind to coastal" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "hill_town"}, "waterfront": {"kind": "promenade"}})
    assert errs and "terrain.kind is hill_town" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "coastal", "coast": "south"}, "waterfront": {"kind": "pier"}})
    assert errs
    spec, errs = validate_city({"terrain": {"kind": "coastal", "coast": "south"}, "waterfront": {"kind": "harbour"}})
    assert not errs and to_town_spec(spec).waterfront.kind == "harbour"


def test_waterfront_layout_time():
    kw = dict(seed=5, terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind="quay"))
    make(**kw)                                               # warm imports
    t = time.time()
    make(**kw)
    assert time.time() - t < 2.0


@pytest.mark.parametrize("kind", ["none", "promenade", "quay", "harbour"])
def test_river_banks_stop_at_the_shore(kind):
    """The green bank strips beside the river end where the land does (and, with a waterfront, at the
    quay or sea wall), instead of running out over the sea."""
    for seed, coast in ((0, "south"), (3, "east")):
        town, parts, _ = make(seed=seed, terrain=Terrain(kind="coastal", coast=coast), waterfront=Waterfront(kind=kind))
        plan = parts["plan"]
        hf = plan.terrain[0]
        banks = [g for g in town.ground if g["role"] == "bank"]
        assert len(banks) > 40                                   # the banks are still there inland
        for g in banks:
            for p in g["points"]:
                assert hf(p[0], p[1]) >= SEA
                assert plan.waterfront is None or not plan.waterfront.beyond_wall((p[0], p[1]))
