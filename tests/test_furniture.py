"""Street furniture, garden boundaries and the main square (urban.furniture)."""

import json
import math

import numpy as np
import pytest

from urban import furniture as F
from urban.generate import TownSpec, make_generated_town
from urban.geom2d import point_in_polygon
from urban.measure import compare_to_spec, measure_town
from urban.scene import scene_payload
from urban.spec import CitySpec, Streetscape, to_town_spec, validate_city
from urban.streets import StreetSettings, WIDTH
from urban.terrain import TerrainSettings
from urban.town import plan_view
from tests.test_urban import FAKE_PLANTS

FULL = {"furniture": "full", "boundaries": "auto", "square": "fountain"}


def make(sc=None, seed=0, terrain=None, **kw):
    ts = TerrainSettings(kind=terrain) if terrain else None
    spec = TownSpec(streets=StreetSettings(seed=seed), seed=seed, terrain=ts, streetscape=sc, **kw)
    return make_generated_town(spec, plants=FAKE_PLANTS)


@pytest.fixture(scope="module")
def plain():
    return make()


@pytest.fixture(scope="module")
def full():
    return make(FULL)


@pytest.fixture(scope="module")
def hilly():
    return make(FULL, terrain="hill_town")


def _normal(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    return n


def _volume(m):
    V = np.array(m["verts"], float)
    vol = 0.0
    for f in m["faces"]:
        P = V[f]
        for i in range(1, len(P) - 1):
            vol += np.dot(P[0], np.cross(P[i], P[i + 1])) / 6
    return vol


# ------------------------------------------------------------------ meshes

@pytest.mark.parametrize("key", sorted(F.furniture_meshes()))
def test_furniture_meshes_are_valid(key):
    m = F.furniture_meshes()[key]
    scene_payload({key: m}, [(key, {"x": 0, "y": 0})])              # passes the scene checks
    V = np.array(m["verts"], float)
    assert np.isfinite(V).all()
    assert abs(V[:, 2].min()) < 1e-6                                  # base at the origin
    for f in m["faces"]:
        assert len(set(f)) == len(f) >= 3
        assert np.linalg.norm(_normal(V[f])) > 1e-6                   # no degenerate face
    assert _volume(m) > 0                                             # normals point outwards overall
    for f in m["faces"]:                                              # bottoms face down, tops face up
        P = V[f]
        n = _normal(P)
        if abs(n[2]) > 0.99 * np.linalg.norm(n) and abs(P[:, 2].max()) < 1e-6:
            assert n[2] < 0
    assert m["bbox"][4] == 0.0 and m["radius"] > 0
    assert len(m["faces"]) <= 120


def test_furniture_sizes():
    ms = F.furniture_meshes()
    assert 3.5 < ms["lamp_lantern"]["bbox"][5] < 4.2
    assert 6.5 < ms["lamp_pole"]["bbox"][5] < 7.5
    assert ms["lamp_pole"]["bbox"][2] < -1.5                         # the arm reaches out to -y, over the street
    assert 0.8 < ms["bench"]["bbox"][5] < 0.9 and 1.7 < ms["bench"]["bbox"][1] * 2 < 1.9
    assert 3.0 < ms["fountain"]["bbox"][1] < 4.1
    assert 10 < ms["monument"]["bbox"][5] < 12


def test_facing_turns_the_front_towards_a_direction():
    for d in ((1, 0), (0, 1), (-1, 0), (0.6, -0.8)):
        th = math.radians(F.facing(d))
        front = (math.sin(th) * 1, -math.cos(th) * 1)                 # local (0, -1) rotated
        assert front[0] == pytest.approx(d[0], abs=1e-3) and front[1] == pytest.approx(d[1], abs=1e-3)


def test_front_runs_leave_a_gate_at_the_door():
    runs = F.front_runs(((0, 0), (12, 0)), (0, 1), door=(5, 0))
    assert len(runs) == 2
    (a0, a1), (b0, b1) = runs
    assert a1[0] < 5 < b0[0] and b0[0] - a1[0] == pytest.approx(F.GATE)
    assert all(p[1] == pytest.approx(F.FRONT_INSET) for r in runs for p in r)
    assert F.front_runs(((0, 0), (2, 0)), (0, 1), door=(1, 0)) == []


def test_boundary_mesh_follows_the_ground():
    B = F.Boundaries()
    B.run("fence", (0, 0), (10, 0), 1.0, 2.0)
    B.run("wall", (0, 5), (10, 5), 0.0)
    m = B.mesh()
    V = np.array(m["verts"])
    fence = V[V[:, 1] < 1]
    assert fence[:, 2].min() == pytest.approx(1.0) and fence[:, 2].max() == pytest.approx(2.0 + F.FENCE[0], abs=0.01)
    assert B.length == {"wall": 10.0, "hedge": 0.0, "fence": 10.0, "railing": 0.0}
    assert m["source"]["kind"] == "boundaries"


# ------------------------------------------------------------------ backward compatibility and determinism

def test_default_spec_has_no_streetscape():
    assert to_town_spec(CitySpec()).streetscape is None
    assert to_town_spec(CitySpec(streetscape=Streetscape())).streetscape is None
    s, errs = validate_city({"streetscape": {"square": "maze"}})
    assert s is None and "streetscape.square" in errs[0]


def test_all_none_is_the_town_without_streetscape(plain):
    town, _ = make({"furniture": "none", "boundaries": "none", "square": "none"})
    assert json.dumps(town.scene(), sort_keys=True) == json.dumps(plain[0].scene(), sort_keys=True)


def test_furniture_and_boundaries_do_not_move_anything(plain):
    town, _ = make({"furniture": "full", "boundaries": "hedges"})
    base = plain[0].instances
    assert town.instances[:len(base)] == base
    assert all(k in town.meshes and town.meshes[k]["source"]["kind"] == "furniture" or k in FAKE_PLANTS
               for k, _ in town.instances[len(base):])


def test_deterministic(full):
    again, _ = make(FULL)
    assert json.dumps(again.scene(), sort_keys=True) == json.dumps(full[0].scene(), sort_keys=True)


# ------------------------------------------------------------------ placement

def test_lamps_stand_on_sidewalks(full):
    town, parts = full
    plan, blocks = parts["plan"], parts["blocks"]
    rings = [(b.sidewalk, b.land) for b in blocks if b.sidewalk]
    lamps = [p for k, p in town.instances if k.startswith("lamp")]
    assert len(lamps) > 60
    g = plan.graph
    for p in lamps:
        x, y = p["x"], p["y"]
        on = any(point_in_polygon(x, y, s) and not (l and point_in_polygon(x, y, l)) for s, l in rings)
        sq = any(parts["use"][b.id] == "square" and point_in_polygon(x, y, b.land) for b in blocks)
        assert on or sq
        for k, q in town.instances:                                   # clear of every tree and building
            if k in town.buildings:
                continue
            if k in FAKE_PLANTS:
                assert math.hypot(q["x"] - x, q["y"] - y) >= F.CLEAR_OF_TREES - 1e-6
    for x, y in [(p["x"], p["y"]) for p in lamps]:                    # never in a carriageway
        for (a, b), kind in g.kind.items():
            from urban.geom2d import point_segment_distance
            assert point_segment_distance((x, y), g.nodes[a], g.nodes[b]) > WIDTH[kind] / 2 - 0.05


def test_lantern_style_in_the_old_town(full):
    town, parts = full
    plan = parts["plan"]
    for k, p in town.instances:
        if k == "lamp_pole":
            assert plan.regularity_at((p["x"], p["y"])) >= 0.3 or math.hypot(p["x"] - plan.centre[0], p["y"] - plan.centre[1]) >= 0.75 * plan.settings.radius


def test_square_has_its_centrepiece(full):
    town, parts = full
    sq = [b for b in parts["blocks"] if parts["use"][b.id] == "square"]
    assert len(sq) == 1
    land = sq[0].land
    assert F.SQUARE_AREA[0] <= sq[0].area <= F.SQUARE_AREA[1]
    found = [p for k, p in town.instances if k == "fountain"]
    assert len(found) == 1 and point_in_polygon(found[0]["x"], found[0]["y"], land)
    benches = [p for k, p in town.instances if k == "bench" and point_in_polygon(p["x"], p["y"], land)]
    assert len(benches) == 6
    for p in benches:                                                 # each bench faces the fountain
        th = math.radians(p["rotation_deg"])
        front = (math.sin(th), -math.cos(th))
        to = (found[0]["x"] - p["x"], found[0]["y"] - p["y"])
        assert front[0] * to[0] + front[1] * to[1] > 0.9 * math.hypot(*to)
    assert not any(k in town.buildings and point_in_polygon(p["x"], p["y"], land) for k, p in town.instances)
    assert town.stats["streetscape"]["centrepiece"] == "fountain"
    assert any(g["role"] == "square" for g in town.ground)


@pytest.mark.parametrize("kind", ["monument", "market", "plain"])
def test_other_squares(kind):
    town, parts = make({"square": kind})
    st = town.stats["streetscape"]
    sq = next(b for b in parts["blocks"] if parts["use"][b.id] == "square")
    if kind == "market":
        stalls = [p for k, p in town.instances if k.startswith("stall")]
        assert st["stalls"] == len(stalls) >= 8
        assert all(point_in_polygon(p["x"], p["y"], sq.land) for p in stalls)
    else:
        assert st["centrepiece"] == (None if kind == "plain" else kind)
    assert st["lamps"] >= 3                                           # corner lamps on the square, even with furniture none


def test_boundaries_on_house_fronts(full):
    town, parts = full
    m = next(t for t in town.terrain if t["source"]["kind"] == "boundaries")
    lengths = town.stats["streetscape"]["boundary_m"]
    assert set(lengths) <= {"wall", "hedge", "fence", "railing"} and lengths.get("railing", 0) > 0
    assert sum(lengths.values()) > 500
    V = np.array(m["verts"])
    assert np.isfinite(V).all() and V[:, 2].max() < 2.0
    assert town.stats["streetscape"]["faces"] < 40_000


def test_measure_and_notes(full):
    town, parts = full
    m = measure_town(town, parts)
    assert m["streetscape"]["lamps"] > 0
    spec = CitySpec(streetscape=Streetscape(**FULL))
    assert not any("square" in n for n in compare_to_spec(spec, m))
    m["streetscape"]["square_m2"] = 0
    assert any("No fountain square" in n for n in compare_to_spec(spec, m))


def test_plan_view_draws_furniture(full, tmp_path):
    town, _ = full
    assert plan_view(town, tmp_path / "p.png", size=512).exists()


# ------------------------------------------------------------------ terrain

def test_furniture_stands_on_the_ground(hilly):
    town, parts = hilly
    surf = [g for g in town.ground if g["role"] in ("sidewalk", "square", "park", "plaza")]
    lamps = [(k, p) for k, p in town.instances if town.meshes.get(k, {}).get("source", {}).get("kind") == "furniture"]
    assert lamps and all("z" in p for _, p in lamps)
    from urban.terrain import plane_fit
    checked = 0
    for k, p in lamps[:200]:
        under = [g for g in surf if point_in_polygon(p["x"], p["y"], [(q[0], q[1]) for q in g["points"]])]
        if not under:
            continue
        zs = []
        for g in under:
            a, b, c = plane_fit(g["points"])
            zs.append(a * p["x"] + b * p["y"] + c + g["z"])
        assert abs(p["z"] - max(zs)) < 0.05
        checked += 1
    assert checked > 50


def test_textured_furniture_has_uvs_and_pbr():
    town, _ = make({"furniture": "some", "square": "monument"}, materials={"style": "auto", "weathering": "lived_in"})
    scene = town.scene()
    m = scene["meshes"]["monument"]
    assert "uvs" in m and all("pbr" in mat for mat in m["materials"])
    lamp = scene["meshes"]["lamp_lantern"]
    assert any(mat["pbr"]["metallic"] > 0.5 for mat in lamp["materials"])
