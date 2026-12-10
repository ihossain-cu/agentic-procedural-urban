"""Lots, building placement and the whole generated town (stand-in plants, so no flora needed)."""

import itertools
import json
import random

import pytest

from urban.designs import catalog
from urban.generate import TownSpec, make_generated_town, place_terrace
from urban.geom2d import point_in_polygon, segment_intersection, signed_area
from urban.lots import Lot, fit_rect, frontage, split_lots
from urban.meshes import building_mesh
from urban.streets import StreetSettings
from tests.test_urban import FAKE_PLANTS

RECT = [(0, 0), (60, 0), (60, 30), (0, 30)]


def test_lots_cover_the_land_and_face_streets():
    lots = split_lots(RECT, 300, random.Random(1))
    assert 3 <= len(lots) <= 9
    assert sum(l.area for l in lots) == pytest.approx(signed_area(RECT), rel=1e-6)
    assert all(l.front is not None and l.frontage > 5 for l in lots)


def test_deep_blocks_are_split_back_to_back():
    square = [(0, 0), (120, 0), (120, 120), (0, 120)]
    lots = split_lots(square, 600, random.Random(2), max_depth=40)
    with_front = [l for l in lots if l.front]
    assert len(with_front) / len(lots) > 0.7
    assert sum(l.area for l in lots) == pytest.approx(14400, rel=1e-6)


def test_frontage_and_fit():
    mid = [(20, 0), (40, 0), (40, 30), (20, 30)]                      # through-lot: street front and back
    front, inward = frontage(mid, RECT)
    assert front == ((20, 0), (40, 0)) and inward == pytest.approx((0, 1))
    corner, _ = frontage([(0, 0), (20, 0), (20, 30), (0, 30)], RECT)
    assert corner == ((0, 30), (0, 0))                                 # corner lot: the longer street side
    assert frontage([(10, 10), (20, 10), (20, 20), (10, 20)], RECT) == (None, None)
    lot = Lot([(0, 0), (20, 0), (20, 30), (0, 30)], ((0, 0), (20, 0)), (0.0, 1.0), 600, 0)
    c = fit_rect(lot, 10, 12, 4.0)
    assert c[0] == pytest.approx((5, 4)) and c[2] == pytest.approx((15, 16))
    assert fit_rect(lot, 22, 12, 4.0) is None and fit_rect(lot, 10, 30, 4.0) is None


def test_terrace_fills_the_frontage_without_overlap():
    designs = catalog(random.Random(3), {"rowhouse": 4, "commercial": 3})
    local = {k: tuple(building_mesh(s)["bbox"][:4]) for k, s in designs.items()}
    lot = Lot([(0, 0), (48, 0), (48, 25), (0, 25)], ((0, 0), (48, 0)), (0.0, 1.0), 1200, 0)
    row = place_terrace(lot, "centre", designs, local, random.Random(4))
    spans = sorted((min(x for x, _ in c), max(x for x, _ in c)) for _, _, c in row)
    assert sum(b - a for a, b in spans) > 0.75 * 48
    assert all(a2 >= b1 - 1e-6 for (_, b1), (a2, _) in zip(spans, spans[1:]))
    assert all(p["rotation_deg"] == pytest.approx(0.0) for _, p, _ in row)    # facing the street at y=0


@pytest.fixture(scope="module")
def generated():
    return make_generated_town(TownSpec(streets=StreetSettings(), seed=3), plants=FAKE_PLANTS)


def _overlap(a, b):
    if any(point_in_polygon(x, y, b) for x, y in _shrink(a)) or any(point_in_polygon(x, y, a) for x, y in _shrink(b)):
        return True
    return any((h := segment_intersection(a[i], a[(i + 1) % 4], b[j], b[(j + 1) % 4])) and 0.01 < h[0] < 0.99 and 0.01 < h[1] < 0.99
               for i in range(4) for j in range(4))


def _shrink(poly, f=0.05):
    cx = sum(x for x, _ in poly) / len(poly)
    cy = sum(y for _, y in poly) / len(poly)
    return [(x + (cx - x) * f, y + (cy - y) * f) for x, y in poly]


def test_generated_town(generated):
    town, parts = generated
    st = town.stats
    assert st["buildings"] > 100 and st["street trees"] > 200 and st["park trees"] > 10
    assert set(st["land_use"]) >= {"centre", "residential", "park"}
    assert all(k in town.meshes for k, _ in town.instances)
    outlines = [c for _, c in town.outlines]
    for a, b in itertools.combinations(outlines, 2):
        assert not _overlap(a, b)
    lands = [b.land for b in parts["blocks"] if b.land]
    assert all(any(all(point_in_polygon(x, y, l) for x, y in _shrink(c)) for l in lands) for c in outlines)
    for k, p in town.instances:
        if k not in town.buildings:
            assert not any(point_in_polygon(p["x"], p["y"], c) for c in outlines), (k, p)
    json.dumps(town.scene())


def test_centre_is_denser_than_the_suburbs(generated):
    town, parts = generated
    use = parts["use"]
    by_use = {}
    for b in parts["blocks"]:
        if b.land and use[b.id] in ("centre", "residential"):
            covered = sum(signed_area(c) for _, c in town.outlines
                          if all(point_in_polygon(x, y, b.land) for x, y in _shrink(c)))
            by_use.setdefault(use[b.id], []).append(covered / b.area)
    mean = {u: sum(v) / len(v) for u, v in by_use.items()}
    assert mean["centre"] > 1.5 * mean["residential"]


def test_generation_is_deterministic(generated):
    again, _ = make_generated_town(TownSpec(streets=StreetSettings(), seed=3), plants=FAKE_PLANTS)
    assert again.instances == generated[0].instances


def _empty_share(town, parts, use_name="residential", reach=20.0, step=4.0):
    """Share of the land of `use_name` blocks farther than `reach` from every building and street edge."""
    from urban.geom2d import centroid, point_segment_distance
    centres = [centroid(c) for _, c in town.outlines]
    far = total = 0
    for b in parts["blocks"]:
        if not b.land or parts["use"][b.id] != use_name:
            continue
        xs, ys = zip(*b.land)
        x = min(xs)
        while x < max(xs):
            y = min(ys)
            while y < max(ys):
                if point_in_polygon(x, y, b.land):
                    total += 1
                    edge = min(point_segment_distance((x, y), b.land[i], b.land[(i + 1) % len(b.land)]) for i in range(len(b.land)))
                    near = edge < reach or any(abs(cx - x) < reach and abs(cy - y) < reach and
                                               ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5 < reach for cx, cy in centres)
                    far += not near
                y += step
            x += step
    return far / total


def test_residential_blocks_have_no_empty_middles(generated):
    town, parts = generated
    assert _empty_share(town, parts) < 0.025      # about 0.04-0.08 before blocks were cut to two rows of lots


def test_ground_layers(generated):
    """River over its banks, streets and bridges over the river, sidewalks a kerb above the street, and
    layers far enough apart (>= 3 cm) not to flicker in distant views."""
    town, _ = generated
    z = {g["role"]: g["z"] for g in town.ground if g["role"] != "marking"}
    assert z["country"] < z["bank"] < z["water"] < z["local"] < z["main"] < z["sidewalk"] < z["residential"]
    levels = sorted(set(z.values()))
    assert min(b - a for a, b in zip(levels, levels[1:])) >= 0.03
    marks = [g["z"] for g in town.ground if g["role"] == "marking"]       # lane markings sit on their street
    from urban.generate import Z
    assert marks and min(marks) >= Z["local"] + 0.02 and max(marks) < Z["sidewalk"]


def test_high_detail_plants_keep_the_town():
    pytest.importorskip("flora")
    from urban.generate import with_plant_detail
    from urban.streets import StreetSettings
    town, _ = make_generated_town(TownSpec(streets=StreetSettings(radius=260, river=False), seed=2))
    full = with_plant_detail(town, "full")
    assert full.instances == town.instances and set(full.meshes) == set(town.meshes)
    plant_keys = {k for k in town.meshes if k not in town.buildings}
    assert all(len(full.meshes[k]["faces"]) > 2 * len(town.meshes[k]["faces"]) for k in plant_keys)
    assert all(full.meshes[k] is town.meshes[k] for k in town.buildings)
    assert full.stats["faces_in_scene"] > 3 * town.stats["faces_in_scene"]
    with pytest.raises(ValueError):
        with_plant_detail(make_generated_town(TownSpec(seed=2), plants=FAKE_PLANTS)[0], "full")
