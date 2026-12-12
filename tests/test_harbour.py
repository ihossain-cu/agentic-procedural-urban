"""Harbour basins (waterfront kind harbour): the basin's site, the breakwater, the jetties, the dredged
floor, and streets and buildings exactly those of a quay town. Stand-in plants, so no flora needed."""

import math

import numpy as np
import pytest

from urban.generate import make_generated_town
from urban.geom2d import dist, point_segment_distance
from urban.harbour import (BASIN_FLOOR, BASIN_MIN, CREST, CREST_TOP, JETTY_DROP, JETTY_LENGTH, Basin,
                           Quayline, basin_site, breakwater_line, in_basin, jetty_positions)
from urban.spec import CitySpec, River, Terrain, Waterfront, to_town_spec
from urban.terrain import SEA
from urban.town import plan_view
from tests.test_bridges import _normal
from tests.test_urban import FAKE_PLANTS
from tests.test_waterfront import scene_hash

CASES = {
    "south_river_0": dict(seed=0, terrain=Terrain(kind="coastal", coast="south")),
    "east_river_3": dict(seed=3, terrain=Terrain(kind="coastal", coast="east")),
    "west_noriver_2": dict(seed=2, terrain=Terrain(kind="coastal", coast="west"), river=River(present=False)),
    "south_steep_5": dict(seed=5, terrain=Terrain(kind="coastal", coast="south", relief="steep")),
}


def make(kind="harbour", **kw):
    spec = to_town_spec(CitySpec(waterfront=Waterfront(kind=kind), **kw))
    town, parts = make_generated_town(spec, plants=FAKE_PLANTS)
    return town, parts, spec


@pytest.fixture(scope="module", params=list(CASES))
def harbour(request):
    return make(**CASES[request.param])


@pytest.fixture(scope="module")
def quay_town():
    return make(kind="quay", **CASES["south_river_0"])


def _mesh(town, kind):
    return next(m for m in town.terrain if m["source"]["kind"] == kind)


def test_harbour_has_a_basin_breakwater_and_jetties(harbour):
    town, parts, _ = harbour
    st = town.stats["waterfront"]["harbour"]
    assert st["basin_m"] >= BASIN_MIN and 2 <= st["jetties"] <= 4 and st["breakwater_m"] > 100
    assert st["faces"] == len(_mesh(town, "breakwater")["faces"]) + len(_mesh(town, "jetties")["faces"])
    assert st["faces"] < 1000


@pytest.mark.parametrize("kind", ["breakwater", "jetties"])
def test_harbour_meshes_are_valid_and_planar(harbour, kind):
    town, _, _ = harbour
    m = _mesh(town, kind)
    V = np.array(m["verts"], dtype=float)
    assert np.isfinite(V).all()
    assert len(m["faces"]) == len(m["face_materials"]) and max(m["face_materials"]) < len(m["materials"])
    for f in m["faces"]:
        P = V[f]
        assert len(f) >= 3 and max(f) < len(V)
        n = _normal(P)
        assert np.linalg.norm(n) > 1e-4
        n = n / np.linalg.norm(n)
        assert np.abs((P - P[0]) @ n).max() < 2e-3


def test_breakwater_faces_point_away_from_its_line_and_up(harbour):
    town, parts, _ = harbour
    wf = parts["plan"].waterfront
    line = breakwater_line(wf, wf.basin)
    m = _mesh(town, "breakwater")
    V = np.array(m["verts"], dtype=float)
    roles = [r["role"] for r in m["materials"]]
    checked = 0
    for f, k in zip(m["faces"], m["face_materials"]):
        if roles[k] != "rubble" or len(f) != 4:
            continue
        P = V[f]
        n = _normal(P)
        c = P.mean(0)
        near = min(((a, b) for a, b in zip(line, line[1:])), key=lambda s: point_segment_distance(tuple(c[:2]), *s))
        a, b = np.array(near[0]), np.array(near[1])
        t = np.clip((c[:2] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        away = c[:2] - (a + t * (b - a))
        if np.linalg.norm(away) > 1.0:                       # the sloping sides, not the end caps
            assert n[:2] @ away > 0 and n[2] > 0
            checked += 1
    assert checked >= 10


def test_breakwater_rises_from_the_sea_bed_and_meets_the_quay(harbour):
    town, parts, _ = harbour
    wf = parts["plan"].waterfront
    line = breakwater_line(wf, wf.basin)
    hf = town.heightfield
    m = _mesh(town, "breakwater")
    crest = [v for v, k in zip(m["faces"], m["face_materials"]) if m["materials"][k]["role"] == "concrete"]
    zs = {round(m["verts"][i][2], 3) for f in crest for i in f}
    assert zs == {round(SEA + CREST_TOP, 3)}
    for p in line:                                            # its foot is below the sea bed all along
        assert min(v[2] for v in m["verts"] if math.dist(v[:2], p) < 30) < min(hf(*p), SEA - 1.0)
    assert point_segment_distance(line[0], *_nearest_edge(wf, line[0])) < 1.5


def _nearest_edge(wf, p):
    return min(zip(wf.edge, wf.edge[1:]), key=lambda s: point_segment_distance(p, *s))


def test_jetties_stand_in_the_basin_clear_of_the_breakwater(harbour):
    town, parts, _ = harbour
    wf = parts["plan"].waterfront
    line = breakwater_line(wf, wf.basin)
    q = Quayline(wf)
    hf = town.heightfield
    for s in jetty_positions(wf, wf.basin):
        tip = q.at(s, JETTY_LENGTH)
        assert in_basin(tip, wf, wf.basin)
        reach = min(point_segment_distance(tip, a, b) for a, b in zip(line, line[1:]))
        assert reach > CREST / 2 + 4.0                        # water between the jetty's end and the crest
        assert hf(*tip) <= BASIN_FLOOR + 1e-6                 # dredged
    m = _mesh(town, "jetties")
    decks = [m["verts"][i][2] for f, k in zip(m["faces"], m["face_materials"])
             if m["materials"][k]["role"] == "deck" for i in f]
    assert min(decks) > SEA + 1.0                             # above the water
    posts = [m["verts"][i] for f, k in zip(m["faces"], m["face_materials"])
             if m["materials"][k]["role"] == "post" for i in f]
    lows = [v for v in posts if v[2] < SEA - 1.0]
    assert lows and all(v[2] < hf(v[0], v[1]) + 0.05 for v in lows)    # into the sea bed


def test_jetty_decks_sit_just_below_the_quay(harbour):
    town, parts, _ = harbour
    wf = parts["plan"].waterfront
    tops = town.stats["waterfront"]["quay_top_m"]
    m = _mesh(town, "jetties")
    deck_top = max(m["verts"][i][2] for f, k in zip(m["faces"], m["face_materials"])
                   if m["materials"][k]["role"] == "deck" for i in f)
    assert tops[0] - JETTY_DROP - 0.1 < deck_top < tops[1] + 0.3


def test_basin_sits_beside_the_river_mouth(harbour):
    town, parts, _ = harbour
    plan = parts["plan"]
    if not plan.river:
        pytest.skip("no river")
    wf = plan.waterfront
    q = Quayline(wf)
    mouth = min(plan.river, key=lambda p: min(point_segment_distance(p, a, b) for a, b in zip(wf.edge, wf.edge[1:])))
    open_end, root = q.at(wf.basin.s_open), q.at(wf.basin.s_root)
    assert dist(open_end, mouth) < dist(root, mouth)
    assert dist(open_end, mouth) < 90.0


def test_streets_and_buildings_are_those_of_a_quay_town(quay_town):
    town, parts, _ = make(**CASES["south_river_0"])
    qt, qp, _ = quay_town
    assert sorted(parts["plan"].graph.kind.items()) == sorted(qp["plan"].graph.kind.items())
    bld = lambda t: sorted((k, p["x"], p["y"]) for k, p in t.instances if k in t.buildings)
    assert bld(town) == bld(qt)
    assert "harbour" not in qt.stats["waterfront"]
    assert not {"breakwater", "jetties"} & {m["source"]["kind"] for m in qt.terrain}


def test_no_basin_on_a_short_quay():
    class WF:
        edge = [(0.0, 0.0), (40.0, 0.0), (80.0, 0.0)]
        inland = [(0.0, 1.0)] * 3
    pieces = [(0, None, None), (1, None, None)]
    assert basin_site(WF, pieces, None, (40.0, 100.0)) is None
    WF.edge = [(float(x), 0.0) for x in range(0, 401, 40)]
    WF.inland = [(0.0, 1.0)] * len(WF.edge)
    b = basin_site(WF, [(k, None, None) for k in range(len(WF.edge) - 1)], None, (200.0, 100.0))
    assert isinstance(b, Basin) and abs((b.lo + b.hi) / 2 - 200.0) < 1e-6


def test_harbour_is_deterministic_scene_valid_and_drawn(tmp_path):
    town, _, spec = make(**CASES["west_noriver_2"])
    again, _ = make_generated_town(spec, plants=FAKE_PLANTS)
    assert scene_hash(again) == scene_hash(town)
    sc = town.scene()
    assert {"breakwater", "jetties", "quay_wall"} <= {m["source"]["kind"] for m in sc["terrain"]}
    from PIL import Image
    img = np.array(Image.open(plan_view(town, tmp_path / "plan.png", 800)).convert("RGB")).reshape(-1, 3)
    deck = np.array([0x8a, 0x6a, 0x48])
    assert (np.abs(img - deck).sum(1) < 6).sum() > 5          # the jetties show in the plan view


def test_textured_harbour_gets_uvs_and_materials():
    town, _, _ = make(materials={"style": "stone"}, **CASES["west_noriver_2"])
    for kind in ("breakwater", "jetties"):
        m = _mesh(town, kind)
        assert len(m["uvs"]) == len(m["faces"])
        assert all("pbr" in mat for mat in m["materials"])


# ------------------------------------------------------------------ measurements and notes

def _coastal(seed, kind):
    coasts = ["south", "east", "west", "north", "south-east", "north-west"]
    kw = dict(seed=seed, terrain=Terrain(kind="coastal", coast=coasts[seed % 6], relief=["gentle", "moderate", "steep"][seed % 3]))
    if seed % 4 == 2:
        kw["river"] = River(present=False)
    return make(kind=kind, **kw)


@pytest.mark.parametrize("kind", ["none", "promenade", "quay"])
def test_waterfront_share_is_calibrated_on_held_out_towns(kind):
    """SHARE_MIN was set on seeds 0-11; on seeds 12-23 every waterfront reaches it and gets no note."""
    from urban.measure import SHARE_MIN, compare_to_spec, measure_town
    shares, reach = [], []
    for seed in range(12, 24, 2):
        town, parts, _ = _coastal(seed, kind)
        w = measure_town(town, parts)["waterfront"]
        assert w["kind"] == kind
        shares.append(w["waterfront_share"])
        reach.append(w["shore_reach_m"])
        spec = CitySpec(seed=seed, terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind=kind))
        assert not [n for n in compare_to_spec(spec, measure_town(town, parts)) if "shore" in n]
    if kind == "none":
        assert np.median(reach) > 30                          # the town stops short of the sea
    else:
        assert min(shares) >= SHARE_MIN and np.median(reach) < 20


def test_waterfront_notes_say_what_is_missing():
    from urban.measure import waterfront_notes
    spec = CitySpec(terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind="harbour"))
    assert waterfront_notes(spec, {"kind": "harbour", "harbour_basin_m": 170, "waterfront_share": 0.9, "shore_reach_m": 3}) == []
    notes = waterfront_notes(spec, {"kind": "none", "waterfront_share": 0.05, "shore_reach_m": 80})
    assert len(notes) == 1 and "no waterfront was built" in notes[0]
    notes = waterfront_notes(spec, {"kind": "harbour", "waterfront_share": 0.2, "shore_reach_m": 45})
    assert len(notes) == 2 and "only 20% of the shore" in notes[0] and "basin" in notes[1]
    assert waterfront_notes(CitySpec(terrain=Terrain(kind="coastal", coast="south")), {"kind": "none"}) == []


def test_only_coastal_towns_measure_a_waterfront(harbour):
    from urban.measure import measure_town
    town, parts, _ = harbour
    w = measure_town(town, parts)["waterfront"]
    assert w["kind"] == "harbour" and w["jetties"] == 3 and w["harbour_basin_m"] == 170
    flat, fparts = make_generated_town(to_town_spec(CitySpec(seed=0)), plants=FAKE_PLANTS)
    assert "waterfront" not in measure_town(flat, fparts)
