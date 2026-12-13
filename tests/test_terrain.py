"""Terrain: the heightfield, the town fitted onto it, the scene format on terrain, and flat towns unchanged.
Stand-in plants, so no flora needed."""

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from urban.generate import TownSpec, make_generated_town
from urban.geom2d import centroid, point_in_polygon, point_segment_distance
from urban.scene import scene_payload
from urban.spec import CitySpec, Terrain, to_town_spec, validate_city
from urban.streets import StreetSettings, grow_streets
from urban.terrain import FLOODPLAIN, KINDS, SINK, WALL_MIN, TerrainSettings, natural_terrain, moisture, plane_fit
from tests.test_urban import FAKE_PLANTS, box_mesh

DATA = Path(__file__).parent / "data" / "flat_scene_sha256.json"


def scene_hash(town) -> str:
    return hashlib.sha256(json.dumps(town.scene(), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ flat towns are exactly as before

def test_flat_towns_are_unchanged():
    """Scenes recorded before terrain existed (tests/data/flat_scene_sha256.json): same JSON, byte for byte."""
    ref = json.loads(DATA.read_text())
    for seed, h in ref["town_spec"].items():
        town, _ = make_generated_town(TownSpec(streets=StreetSettings(), seed=int(seed)), plants=FAKE_PLANTS)
        assert scene_hash(town) == h, f"flat town seed {seed} changed"
        assert "terrain" not in town.scene() and all("z" not in p for _, p in town.instances)
    for seed, h in ref["city_spec"].items():
        spec = CitySpec(seed=int(seed))
        assert to_town_spec(spec).terrain is None
        town, _ = make_generated_town(to_town_spec(spec), plants=FAKE_PLANTS)
        assert scene_hash(town) == h, f"flat city spec seed {seed} changed"


# ------------------------------------------------------------------ the heightfield

@pytest.fixture(scope="module")
def plan():
    return grow_streets(StreetSettings(seed=3))


def _extent(plan, pad=300.0):
    xs, ys = zip(*plan.boundary)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


@pytest.mark.parametrize("kind", KINDS)
def test_heightfield_is_deterministic_finite_and_in_range(plan, kind):
    ts = TerrainSettings(kind=kind, relief=20.0, coast=-math.pi / 2 if kind == "coastal" else None)
    a, river, d = natural_terrain(plan, ts, _extent(plan), seed=3)
    b, _, _ = natural_terrain(plan, ts, _extent(plan), seed=3)
    c, _, _ = natural_terrain(plan, ts, _extent(plan), seed=4)
    assert np.array_equal(a.h, b.h) and not np.array_equal(a.h, c.h)
    assert np.isfinite(a.h).all()
    assert a.h.max() - a.h.min() < 2.0 * ts.relief + 5        # the town's relief, plus the countryside
    # the river never runs uphill, and its banks stand above the water
    assert np.all(np.diff(river.water) <= 1e-9)
    assert river.water[0] > river.water[-1] - 1e-9
    k = len(river.pts) // 2
    p = river.pts[k]
    assert a(p[0], p[1]) < river.water[k]                        # the channel is under the water
    m = moisture(a, d)
    assert m.shape == a.shape and 0.0 <= m.min() and m.max() <= 1.0
    assert m[d < 20].mean() > m[d > 300].mean()                   # wetter by the river


def test_hill_town_centre_is_high(plan):
    hf, _, _ = natural_terrain(plan, TerrainSettings(kind="hill_town", relief=20.0), _extent(plan), seed=3)
    assert hf(*plan.centre) > np.percentile(hf.h, 75)


def test_terrain_mesh_is_valid(plan):
    hf, _, _ = natural_terrain(plan, TerrainSettings(kind="rolling"), _extent(plan), seed=3)
    m = hf.to_mesh()
    V = np.array(m["verts"])
    F = np.array(m["faces"])
    assert np.isfinite(V).all() and F.min() >= 0 and F.max() < len(V)
    n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
    assert (n[:, 2] > 0).all()                                    # every quad faces up
    scene_payload({}, [], terrain=[m])                            # passes the scene's mesh checks


# ------------------------------------------------------------------ the town on the terrain

@pytest.fixture(scope="module", params=[("hill_town", 6), ("valley", 0)])
def tt(request):
    kind, seed = request.param
    spec = TownSpec(streets=StreetSettings(), seed=seed, terrain=TerrainSettings(kind=kind))
    town, parts = make_generated_town(spec, plants=FAKE_PLANTS)
    return town, parts, spec


def _ground3(town, roles):
    return [g for g in town.ground if g.get("role") in roles and len(g["points"][0]) == 3]


def test_terrain_town_is_deterministic(tt):
    town, _, spec = tt
    again, _ = make_generated_town(spec, plants=FAKE_PLANTS)
    assert scene_hash(again) == scene_hash(town)


def test_scene_has_terrain_and_heights(tt):
    town, _, _ = tt
    sc = town.scene()
    kinds = [m["source"]["kind"] for m in sc["terrain"]]
    assert kinds[0] == "terrain" and "retaining_walls" in kinds
    assert all(len(g["points"][0]) == 3 for g in town.ground)     # every ground polygon has heights
    assert all("z" in p for _, p in town.instances)
    st = town.stats["terrain"]
    assert st["relief_m"] > 10 and 0 <= st["streets_over_15pct"] <= st["streets_over_10pct"] <= 1


def test_streets_are_straight_grades_and_bridges_clear_the_water(tt):
    town, parts, _ = tt
    plan = parts["plan"]
    g = plan.graph
    tg = parts["town_ground"]
    streets = _ground3(town, ("main", "local"))
    quads = [s for s in streets if len(s["points"]) == 4]
    assert len(quads) >= 4 * len(g.kind)                          # streets in pieces a few metres long
    twist = np.array([abs(q["points"][0][2] + q["points"][2][2] - q["points"][1][2] - q["points"][3][2]) for q in quads])
    assert np.percentile(twist, 99) < 0.25                        # pieces close to planar (bent only where a
    assert np.median(twist) < 0.01                                # steep street meets a level one)
    checked = 0                                                   # away from junctions: the street's own ramp
    for (a, b) in g.kind:
        pa, pb = g.nodes[a], g.nodes[b]
        mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
        others = [e for e in g.edges_near(mid, mid, 40.0) if set(e) != {a, b}]
        far = all(point_segment_distance(mid, g.nodes[x], g.nodes[y]) > 30.0 for x, y in others)
        if far:
            checked += 1
            assert abs(tg.surface_z([mid])[0] - (tg.node_z[a] + tg.node_z[b]) / 2) < 0.01
    assert checked >= 10
    if plan.river:                                                # a street over the water stays above it
        water = [w for w in town.ground if w["role"] == "water"]
        assert water and all(len(w["points"]) == 4 for w in water)
        bridges = 0
        for q in quads:
            mid = np.mean([p[:2] for p in q["points"]], axis=0)
            if not point_in_polygon(mid[0], mid[1], plan.river_polygon):
                continue
            bridges += 1
            near = min((p[2] for w in water for p in w["points"] if math.dist(p[:2], mid) < 40), default=-math.inf)
            assert min(p[2] for p in q["points"]) >= near + FLOODPLAIN - 0.05
        assert bridges >= 1


def test_streets_meet_without_steps(tt):
    """Round every junction the street pieces and the junction pad overlap: where they do, they must be at
    the same height (before this, each street was one planar slab and the pad a flat disc, and they
    crossed with steps of up to 2.6 m at junctions on slopes)."""
    from skimage.measure import points_in_poly

    town, parts, _ = tt
    g = parts["plan"].graph
    pts = np.array([(g.nodes[v][0] + dx, g.nodes[v][1] + dy) for v, nb in g.adj.items() if len(nb) >= 2
                    for dx in np.arange(-12, 12.1, 2.5) for dy in np.arange(-12, 12.1, 2.5)])
    lo, hi = np.full(len(pts), np.inf), np.full(len(pts), -np.inf)
    for gp in _ground3(town, ("main", "local")):
        P = np.array(gp["points"])
        box = (pts[:, 0] >= P[:, 0].min()) & (pts[:, 0] <= P[:, 0].max()) & (pts[:, 1] >= P[:, 1].min()) & (pts[:, 1] <= P[:, 1].max())
        idx = np.flatnonzero(box)
        if not len(idx):
            continue
        idx = idx[points_in_poly(pts[idx], P[:, :2])]
        a, b, c = plane_fit(P)
        z = a * pts[idx, 0] + b * pts[idx, 1] + c
        lo[idx], hi[idx] = np.minimum(lo[idx], z), np.maximum(hi[idx], z)
    spread = (hi - lo)[np.isfinite(lo) & (hi > lo)]
    assert len(spread) > 500
    assert np.percentile(spread, 99) < 0.1 and spread.max() < 0.35


def test_lots_and_parks_are_flat_or_planar_terraces(tt):
    town, _, _ = tt
    lots = _ground3(town, ("centre", "mixed", "residential", "retail"))
    parks = _ground3(town, ("park",))
    assert lots
    for g in lots:
        zs = [p[2] for p in g["points"]]
        assert max(zs) - min(zs) < 1e-6
    for g in parks:
        a, b, c = plane_fit(g["points"])
        assert all(abs(a * p[0] + b * p[1] + c - p[2]) < 0.01 for p in g["points"])


def test_retaining_walls_are_vertical_and_close_steps(tt):
    town, _, _ = tt
    walls = next(m for m in town.scene()["terrain"] if m["source"]["kind"] == "retaining_walls")
    V = np.array(walls["verts"])
    for f in walls["faces"]:
        P = V[f]
        assert len(f) in (3, 4)
        assert len({tuple(np.round(p[:2], 3)) for p in P}) == 2                # all in one vertical plane
        assert P[:, 2].max() - P[:, 2].min() > WALL_MIN - 1e-6                 # it closes a real step
        n = np.cross(P[1] - P[0], P[-1] - P[0])
        assert np.linalg.norm(n) > 1e-6 and abs(n[2]) < 1e-6 * np.linalg.norm(n) + 1e-9   # horizontal normal


def test_buildings_stand_on_their_lot_terrace(tt):
    town, _, _ = tt
    lots = _ground3(town, ("centre", "mixed", "residential", "retail"))
    for (key, p), (k2, corners) in zip([i for i in town.instances if i[0] in town.buildings], town.outlines):
        assert key == k2
        c = centroid(corners)
        z = [g["points"][0][2] for g in lots if point_in_polygon(c[0], c[1], [q[:2] for q in g["points"]])]
        assert z and any(abs(p["z"] - zz) < 0.006 for zz in z)


def test_ground_stays_under_town_surfaces(tt):
    town, _, _ = tt
    hf = town.heightfield
    surfaces = _ground3(town, ("main", "local", "sidewalk", "centre", "mixed", "residential", "retail", "park"))
    worst = -math.inf
    for g in surfaces:
        a, b, c = plane_fit(g["points"])
        cx, cy = centroid([p[:2] for p in g["points"]])
        inner = [[cx, cy, 0]] if point_in_polygon(cx, cy, [q[:2] for q in g["points"]]) else []   # concave plazas
        for x, y, _ in g["points"] + inner:
            worst = max(worst, hf(x, y) - (a * x + b * y + c))
    assert worst <= -SINK + 1e-6


def test_plants_on_the_ground_and_nothing_under_water(tt):
    town, parts, _ = tt
    hf = town.heightfield
    water = [w for w in town.ground if w["role"] == "water"]
    for key, p in town.instances:
        assert math.isfinite(p["z"])
        if key in town.buildings:
            continue
        assert p["z"] >= hf(p["x"], p["y"]) - 0.02          # a plant is never sunk into the ground mesh
    # each plant stands on what is under it: a lot, park or sidewalk, else the ground mesh
    surfaces = [(g, plane_fit(g["points"]), [q[:2] for q in g["points"]])
                for g in _ground3(town, ("sidewalk", "centre", "mixed", "residential", "retail", "park"))]
    off = 0
    for key, p in town.instances:
        if key in town.buildings:
            continue
        x, y = p["x"], p["y"]
        under = [a * x + b * y + c for g, (a, b, c), poly in surfaces if point_in_polygon(x, y, poly)]
        if under:
            off += min(abs(p["z"] - z) for z in under) > 0.3
        else:
            off += abs(p["z"] - hf(x, y)) > 0.05
    plants = sum(1 for k, _ in town.instances if k not in town.buildings)
    assert off <= 0.01 * plants
    for w in water:
        for x, y, z in w["points"]:
            near = [p["z"] for _, p in town.instances if math.dist((p["x"], p["y"]), (x, y)) < 3.0]
            assert all(zz >= z - 0.05 for zz in near)


def test_terrain_layout_time():
    spec = TownSpec(streets=StreetSettings(), seed=5, terrain=TerrainSettings(kind="hill_town"))
    make_generated_town(spec, plants=FAKE_PLANTS)                 # warm imports
    t = time.time()
    make_generated_town(spec, plants=FAKE_PLANTS)
    assert time.time() - t < 2.0


# ------------------------------------------------------------------ specification and scene format

def test_city_spec_terrain_fields():
    assert CitySpec().terrain.kind == "flat"
    ts = to_town_spec(CitySpec(terrain=Terrain(kind="hill_town", relief="steep", high_ground="north"))).terrain
    assert ts.kind == "hill_town" and ts.relief == 45.0 and ts.high_ground == pytest.approx(math.pi / 2)
    _, errs = validate_city({"terrain": {"kind": "valley"}, "river": {"present": False}})
    assert errs and "needs a river" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "rolling", "high_ground": "east"}})
    assert errs and "only used when kind is hill_town" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "mountains"}})
    assert errs and errs[0].startswith("terrain.kind")


def test_scene_validation_of_heights():
    m = box_mesh()
    ok = scene_payload({"a": m}, [("a", {"x": 0, "z": 2.5})], [{"points": [[0, 0, 1], [1, 0, 1], [1, 1, 1]], "color": "#fff"}],
                       terrain=[m])
    assert ok["terrain"] and ok["instances"][0]["placement"]["z"] == 2.5
    assert "terrain" not in scene_payload({"a": m}, [("a", {})])
    with pytest.raises(ValueError, match="all be"):
        scene_payload({}, [], [{"points": [[0, 0], [1, 0, 1], [1, 1, 1]], "color": "#fff"}])
    with pytest.raises(ValueError, match="not a number"):
        scene_payload({}, [], [{"points": [[0, 0, float("nan")], [1, 0, 1], [1, 1, 1]], "color": "#fff"}])
    with pytest.raises(ValueError, match="not a number"):
        scene_payload({"a": m}, [("a", {"z": float("nan")})])
    with pytest.raises(ValueError, match="terrain 0"):
        scene_payload({}, [], terrain=[{"verts": []}])


def _blender():
    exe = os.environ.get("BLENDER_PATH", "blender")
    return exe if (shutil.which(exe) or Path(exe).is_file()) else None


@pytest.mark.skipif(_blender() is None, reason="needs Blender (blender on PATH or BLENDER_PATH)")
def test_blender_renders_a_scene_on_terrain(tmp_path):
    from urban.scene import render_scene

    hf_mesh = {"verts": [[-20, -20, 0], [20, -20, 2], [20, 20, 4], [-20, 20, 2]], "faces": [[0, 1, 2, 3]],
               "face_materials": [0], "materials": [{"role": "country", "color": "#9fb57f"}]}
    sc = scene_payload({"a": box_mesh()}, [("a", {"x": 0, "y": 0, "z": 2.0})],
                       [{"points": [[-5, -5, 1.5], [5, -5, 2.5], [5, 5, 3.5], [-5, 5, 2.5]], "color": "#555555",
                         "z": 0.15, "role": "street"}], terrain=[hf_mesh])
    res = render_scene(sc, tmp_path, views=("aerial", "top"), resolution=64, timeout_s=300)
    assert res.stats["terrain_meshes"] == 1 and set(res.renders) == {"aerial", "top"}
    assert all(Path(p).is_file() for p in res.renders.values())


# ------------------------------------------------------------------ step 2: streets that follow the slope, coastal towns

def _steep(seed, aware, kind="hill_town", relief=45.0, **kw):
    ts = TerrainSettings(kind=kind, relief=relief, slope_aware=aware, **kw)
    return make_generated_town(TownSpec(streets=StreetSettings(), seed=seed, terrain=ts), plants=FAKE_PLANTS)


@pytest.mark.parametrize("seed", [0, 6])
def test_streets_follow_the_slope(seed):
    off, _ = _steep(seed, False)
    on, parts = _steep(seed, True)
    a, b = off.stats["terrain"], on.stats["terrain"]
    assert b["streets_over_15pct"] < 0.5 * a["streets_over_15pct"]
    assert b["streets_over_15pct"] < 0.05 and b["street_grade_p90"] < a["street_grade_p90"]
    assert on.stats.get("buildings", 0) > 100                       # still a town, not a few streets
    assert parts["plan"].terrain is not None                         # the ground the streets grew on is reused


def test_slope_steering_does_not_touch_flat_towns():
    """Flat towns: no terrain, so growth is the same random sequence (also checked by the recorded hashes)."""
    a = grow_streets(StreetSettings(seed=4))
    b = grow_streets(StreetSettings(seed=4), None)
    assert a.graph.nodes == b.graph.nodes and a.terrain is None


@pytest.fixture(scope="module")
def coast():
    spec = to_town_spec(CitySpec(seed=0, terrain=Terrain(kind="coastal", coast="south")))
    return make_generated_town(spec, plants=FAKE_PLANTS)


def test_coastal_town_stays_on_land(coast):
    town, parts = coast
    plan = parts["plan"]
    hf = plan.terrain[0]
    assert any(m["source"]["kind"] == "sea" for m in town.terrain)
    # the sea lies to the south of the centre, the land rises inland
    cx, cy = plan.centre
    assert hf(cx, cy - 0.8 * plan.settings.radius) < 0 < hf(cx, cy) < hf(cx, cy + 0.6 * plan.settings.radius)
    for n in plan.graph.adj:                                          # no street runs into the sea
        assert hf(*plan.graph.nodes[n]) > 0.0
    for key, p in town.instances:
        assert p["z"] > 0.0
    assert town.stats["terrain"]["sea_share_in_town"] > 0.0


def test_coastal_river_reaches_the_sea_at_sea_level(coast):
    town, parts = coast
    river = parts["plan"].terrain[1]
    assert river.water[-1] == pytest.approx(0.0) and np.all(np.diff(river.water) <= 1e-9)
    hf = parts["plan"].terrain[0]
    for g in town.ground:                                             # no river bank drawn out over the sea
        if g["role"] == "bank":
            assert max(hf(p[0], p[1]) for p in g["points"]) > 0.0


def test_city_spec_coast_fields():
    _, errs = validate_city({"terrain": {"kind": "coastal"}})
    assert errs and "needs coast" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "hill_town", "coast": "south"}})
    assert errs and "only used when kind is coastal" in errs[0]
    _, errs = validate_city({"terrain": {"kind": "coastal", "coast": "south"}, "river": {"flow": "west-east"}})
    assert errs and "towards the sea" in errs[0]
    spec, errs = validate_city({"terrain": {"kind": "coastal", "coast": "south"}, "river": {"flow": "south-north"}})
    assert not errs
    st = to_town_spec(CitySpec(terrain=Terrain(kind="coastal", coast="east"))).streets
    assert st.river_angle == pytest.approx(0.0)                       # a river with no course runs to the sea


# ------------------------------------------------------------------ step 3: plants by moisture and slope, woodland

def test_habitat_weights_follow_moisture_and_slope():
    from urban.vegetation import habitat_weights
    mix = {"willow": 1, "pine": 1, "oak": 1}
    wet, dry_steep = habitat_weights(mix, 0.9, 1.0), habitat_weights(mix, 0.05, 25.0)
    assert set(wet) == set(dry_steep) == set(mix)                    # only the shares change
    assert wet["willow"] > wet["oak"] > wet["pine"]
    assert dry_steep["pine"] > dry_steep["oak"] > dry_steep["willow"]
    flat = habitat_weights(mix, 0.35, 0.0)
    assert flat == pytest.approx(mix)                                # moderate, level ground: the plain mix


def test_species_follow_the_ground():
    """On a steep hill town, the plants off the streets on dry slopes are more often pines with habitat on."""
    from urban.streets import WIDTH
    from urban.geom2d import point_segment_distance

    def pine_share(hab):
        town, parts = _steep(6, True, habitat=hab)
        plan = parts["plan"]
        g, hf = plan.graph, plan.terrain[0]
        slope = hf.slope_deg()
        n = pines = 0
        for k, p in town.instances:
            if k in town.buildings:
                continue
            x, y = p["x"], p["y"]
            if any(abs(point_segment_distance((x, y), g.nodes[a], g.nodes[b]) - (WIDTH[g.kind[(a, b)]] / 2 + 1.3)) < 0.05
                   for a, b in g.edges_near((x, y), (x, y), 15)):
                continue                                              # street trees keep one species a street
            j, i = int((y - hf.y0) / hf.cell), int((x - hf.x0) / hf.cell)
            if slope[j, i] > 6:
                n += 1
                pines += k.startswith("pine")
        return pines / max(n, 1)
    assert pine_share(True) > pine_share(False) + 0.1


def test_woodland_is_outside_the_town_and_leaves_the_town_alone():
    from urban.geom2d import point_segment_distance
    from urban.vegetation import MAX_PLANT_SLOPE

    base, _ = _steep(6, True, relief=20.0)
    town, parts = _steep(6, True, relief=20.0, woodland=0.2)
    n = town.stats["woodland trees"]
    assert n > 200 and "woodland trees" not in base.stats
    assert town.instances[:-n] == base.instances                    # its own random numbers: the town is unchanged
    plan = parts["plan"]
    hf = plan.terrain[0]
    slope = hf.slope_deg()
    g = plan.graph
    for k, p in town.instances[-n:]:
        x, y = p["x"], p["y"]
        assert not point_in_polygon(x, y, plan.boundary)
        j, i = int((y - hf.y0) / hf.cell), int((x - hf.x0) / hf.cell)
        assert slope[j, i] <= MAX_PLANT_SLOPE + 1e-9
        assert all(point_segment_distance((x, y), g.nodes[a], g.nodes[b]) > 5 for a, b in g.edges_near((x, y), (x, y), 15))
    again, _ = _steep(6, True, relief=20.0, woodland=0.2)
    assert scene_hash(again) == scene_hash(town)


def test_city_spec_woodland():
    assert to_town_spec(CitySpec(terrain=Terrain(kind="rolling", woodland="some"))).terrain.woodland == 0.2
    assert CitySpec().terrain.woodland == "none"


# --- measurements and notes for the critic (step 4) ---

from urban.measure import measure_town, terrain_notes  # noqa: E402

CALIBRATION = [{"kind": "rolling"}, {"kind": "hill_town"}, {"kind": "hill_town", "high_ground": "north"},
               {"kind": "valley", "relief": "gentle"}, {"kind": "coastal", "coast": "south"},
               {"kind": "rolling", "relief": "steep"}]


@pytest.fixture(scope="module")
def held_out():
    """Towns from seeds the note thresholds were not set on (they were set on seeds 0-11)."""
    out = []
    for seed in (12, 13, 14):
        for t in CALIBRATION:
            spec = CitySpec(seed=seed, terrain=Terrain(**t))
            town, parts = make_generated_town(to_town_spec(spec), plants=FAKE_PLANTS)
            out.append((t, measure_town(town, parts)["terrain"]))
    return out


def test_terrain_measurements_are_none_on_flat_ground():
    town, parts = make_generated_town(to_town_spec(CitySpec(seed=1)), plants=FAKE_PLANTS)
    m = measure_town(town, parts)
    assert m["terrain"] is None and terrain_notes(CitySpec(seed=1), m["terrain"]) == []
    assert terrain_notes(CitySpec(seed=1, terrain=Terrain(kind="rolling")), None)[0].startswith("The ground is flat")


def test_towns_made_as_asked_get_no_terrain_notes(held_out):
    for t, m in held_out:
        assert terrain_notes(CitySpec(terrain=Terrain(**t)), m) == [], (t, m)


def test_terrain_notes_catch_the_wrong_ground(held_out):
    def made(**t):
        return [m for spec, m in held_out if spec == t]

    def caught(asked, towns, words):
        notes = [terrain_notes(CitySpec(terrain=Terrain(**asked)), m) for m in towns]
        assert all(any(words in n for n in ns) for ns in notes), (asked, notes)

    caught({"kind": "hill_town", "high_ground": "south"}, made(kind="hill_town", high_ground="north"), "high ground lies")
    caught({"kind": "coastal", "coast": "east"}, made(kind="coastal", coast="south"), "The sea lies")
    caught({"kind": "coastal", "coast": "south"}, made(kind="rolling"), "sea barely reaches")
    caught({"kind": "valley", "relief": "gentle"}, made(kind="hill_town"), "does not read as a valley")
    caught({"kind": "hill_town"}, made(kind="valley", relief="gentle"), "does not stand on the hill")
    caught({"kind": "rolling", "relief": "gentle"}, made(kind="rolling", relief="steep"), "reads as steep")
    caught({"kind": "rolling", "relief": "steep"}, made(kind="rolling"), "reads as moderate")


def test_terrain_measurements_follow_the_request(held_out):
    for t, m in held_out:
        if t.get("high_ground") == "north":
            assert m["high_ground"] in ("north", "north-west", "north-east")
        if t["kind"] == "coastal":
            assert m["sea"] == "south" and m["sea_share"] > 0.15
        else:
            assert m["sea_share"] == 0 and "sea" not in m
        if t["kind"] == "valley":
            assert m["valley_rise_m"] > 0.5 * m["relief_m"]
