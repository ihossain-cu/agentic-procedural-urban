"""Bridges with form: beam and arch structures, deck clearance on terrain, parapets on flat ground."""

import math

import numpy as np
import pytest

from urban.bridges import BANK_REACH, DECK_ABOVE_WATER, SPRING, crossings
from urban.generate import TownSpec, make_generated_town
from urban.geom2d import point_in_polygon, polyline_buffer
from urban.spec import CitySpec, River, Terrain, to_town_spec
from urban.streets import StreetSettings
from urban.terrain import TerrainSettings, plane_fit
from tests.test_urban import FAKE_PLANTS


def make(style, kind="valley", seed=0, **kw):
    ts = None if kind == "flat" else TerrainSettings(kind=kind)
    spec = TownSpec(streets=StreetSettings(seed=seed), seed=seed, terrain=ts, bridges=style, **kw)
    town, parts = make_generated_town(spec, plants=FAKE_PLANTS)
    return town, parts, spec


@pytest.fixture(scope="module", params=["beam", "arch"])
def valley(request):
    return (request.param,) + make(request.param)


def _mesh(town):
    return next(m for m in town.terrain if m["source"]["kind"] == "bridges")


def _normal(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    return n


def test_bridge_mesh_is_valid(valley):
    style, town, parts, _ = valley
    m = _mesh(town)
    assert m["source"]["style"] == style
    V = np.array(m["verts"], dtype=float)
    assert np.isfinite(V).all()
    assert len(m["faces"]) == len(m["face_materials"]) and max(m["face_materials"]) < len(m["materials"])
    for f in m["faces"]:
        P = V[f]
        assert len(f) >= 3 and max(f) < len(V)
        n = _normal(P)
        assert np.linalg.norm(n) > 1e-4                          # not degenerate
        n = n / np.linalg.norm(n)
        assert np.abs((P - P[0]) @ n).max() < 2e-3               # planar
    st = town.stats["bridges"]
    assert st["style"] == style and st["count"] == len(crossings(parts["plan"].graph, parts["plan"].river)) >= 1


def test_boxes_face_outwards(valley):
    """Every face of a pier, slab or abutment points away from its own box's centre."""
    _, town, _, _ = valley
    m = _mesh(town)
    V = np.array(m["verts"], dtype=float)
    faces = m["faces"]
    k = 0
    checked = 0
    while k + 6 <= len(faces):
        group = faces[k:k + 6]
        P = [V[f] for f in group]
        if all(len(f) == 4 for f in group) and abs(_normal(P[0])[2]) > 0 and _normal(P[0])[2] < 0 < _normal(P[1])[2]:
            c = np.vstack(P).mean(0)
            for Q in P:
                assert _normal(Q) @ (Q.mean(0) - c) > 0
            checked += 1
            k += 6
        else:
            k += 1
    assert checked >= 4


def _deck_at(town, c):
    zs = []
    for g in town.ground:
        if g["role"] in ("main", "local") and len(g["points"]) == 4:
            poly = [p[:2] for p in g["points"]]
            if point_in_polygon(c[0], c[1], poly):
                a, b, d = plane_fit(g["points"])
                zs.append(a * c[0] + b * c[1] + d + g["z"])
    return max(zs)


def test_decks_clear_the_water_on_terrain(valley):
    style, town, parts, _ = valley
    plan = parts["plan"]
    river = plan.terrain[1]
    for a, b, c, _ in crossings(plan.graph, plan.river):
        assert _deck_at(town, c) >= float(river.water_at(*c)[0]) + DECK_ABOVE_WATER[style] - 0.05


def test_piers_stand_in_the_channel_and_arches_spring_above_the_water(valley):
    style, town, parts, _ = valley
    plan = parts["plan"]
    river = plan.terrain[1]
    zone = polyline_buffer(plan.river, plan.settings.river_width / 2 + BANK_REACH + 3.0)
    m = _mesh(town)
    V = np.array(m["verts"], dtype=float)
    low = 0
    for f in m["faces"]:
        P = V[f]
        x, y = P[:, :2].mean(0)
        w = float(river.water_at(x, y)[0])
        if P[:, 2].min() < w:                                     # anything under the water is in the channel
            low += 1
            assert point_in_polygon(x, y, zone)
        n = _normal(P)
        if style == "arch" and n[2] < -0.3 * np.linalg.norm(n) and P[:, 2].max() - P[:, 2].min() > 0.01:
            assert P[:, 2].min() >= w + SPRING - 0.01             # a sloping soffit: the arch, above the water
    assert low > 0


def test_flat_town_bridges_have_parapets_only():
    town, parts, _ = make("arch", kind="flat")
    m = _mesh(town)
    assert set(m["face_materials"]) == {1}
    assert min(v[2] for v in m["verts"]) >= 0.0
    assert town.heightfield is None and "terrain" not in town.stats
    town.scene()                                                  # passes validation


def test_bridges_are_deterministic():
    a, _, spec = make("beam", kind="hill_town", seed=2)
    b, _ = make_generated_town(spec, plants=FAKE_PLANTS)
    assert _mesh(a) == _mesh(b)


def test_textured_bridges_get_uvs_and_materials():
    town, _, _ = make("arch", materials={"style": "stone", "weathering": "old"})
    m = _mesh(town)
    assert len(m["uvs"]) == len(m["faces"])
    assert all(math.isfinite(c) for uv in m["uvs"] for p in uv for c in p)
    assert all("pbr" in mat for mat in m["materials"])


def test_city_spec_bridges():
    assert CitySpec().river.bridges == "plain" and to_town_spec(CitySpec()).bridges is None
    assert to_town_spec(CitySpec(river=River(bridges="arch"))).bridges == "arch"
    assert to_town_spec(CitySpec(river=River(present=False, bridges="arch"))).bridges is None
    spec = to_town_spec(CitySpec(terrain=Terrain(kind="valley"), river=River(bridges="beam")))
    assert spec.bridges == "beam" and spec.terrain is not None


def test_terrain_towns_report_their_faces_with_or_without_bridges():
    """faces_terrain is reported for every terrain town (the command line prints it), plain bridges too."""
    for style in (None, "arch"):
        town, _, _ = make(style, kind="hill_town", seed=1)
        assert town.stats["faces_terrain"] == sum(len(m["faces"]) for m in town.terrain)
    flat, _, _ = make(None, kind="flat")
    assert "faces_terrain" not in flat.stats
