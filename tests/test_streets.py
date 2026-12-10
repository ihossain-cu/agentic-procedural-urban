"""Street growth, planarity, blocks and the 2-D geometry they rest on. Pure Python, fast."""

import itertools
import math

import pytest

from urban.blocks import block_stats, find_blocks
from urban.geom2d import (angle_diff, clip_half_plane, heading, inset, is_simple, oriented_box, point_in_polygon,
                          robust_inset, segment_intersection, signed_area)
from urban.streets import StreetGraph, StreetSettings, faces, grow_streets

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_geometry_basics():
    assert signed_area(SQUARE) == 100
    assert segment_intersection((0, 0), (2, 2), (0, 2), (2, 0)) == pytest.approx((0.5, 0.5))
    assert segment_intersection((0, 0), (1, 0), (0, 1), (1, 1)) is None
    assert signed_area(inset(SQUARE, 1.0)) == pytest.approx(64)
    assert inset(SQUARE, 6.0) is None                                    # collapses
    assert signed_area(clip_half_plane(SQUARE, (5, 0), (0, 1))) == pytest.approx(50)   # left of x=5
    c, ang, L, W = oriented_box([(0, 0), (20, 0), (20, 5), (0, 5)])
    assert (L, W) == pytest.approx((20, 5)) and angle_diff(ang, 0) % math.pi < 1e-6
    assert not is_simple([(0, 0), (10, 10), (10, 0), (0, 10)])


def test_robust_inset_survives_short_kinks():
    kinked = [(0, 0), (40, 0), (40, 20), (40.6, 20.4), (40, 21), (40, 40), (0, 40)]
    out = robust_inset(kinked, 5.0)
    assert out is not None and signed_area(out) == pytest.approx(30 * 30, rel=0.05)


def test_crossing_streets_make_a_junction():
    g = StreetGraph()
    g.add_street((0, 0), (100, 0))
    g.add_street((50, -50), (50, 50))
    hub = g.nodes_near((50, 0), 0.1)
    assert len(hub) == 1 and g.degree(hub[0]) == 4 and g.edge_count() == 4
    g.add_street((0, 30), (50, 30))                     # ends on the north street: T-junction
    t = g.nodes_near((50, 30), 0.1)
    assert len(t) == 1 and g.degree(t[0]) == 3


def _edges(plan):
    g = plan.graph
    return [(g.nodes[a], g.nodes[b], k, a, b) for (a, b), k in g.kind.items()]


@pytest.fixture(scope="module")
def plan():
    return grow_streets(StreetSettings(seed=4))


def test_network_is_planar(plan):
    es = _edges(plan)
    for (p, q, _, a, b), (r, s, _, c, d) in itertools.combinations(es, 2):
        if {a, b} & {c, d}:
            continue
        hit = segment_intersection(p, q, r, s)
        assert not (hit and 1e-6 < hit[0] < 1 - 1e-6 and 1e-6 < hit[1] < 1 - 1e-6), (p, q, r, s)


def test_only_main_roads_bridge_the_river(plan):
    river = plan.river
    for p, q, kind, *_ in _edges(plan):
        if any(segment_intersection(p, q, a, b) for a, b in zip(river, river[1:])):
            assert kind == "main"


def test_streets_stay_in_town_and_meet_at_reasonable_angles(plan):
    g = plan.graph
    local_nodes = {n for (a, b), k in g.kind.items() if k == "local" for n in (a, b)}
    inside = sum(point_in_polygon(*g.nodes[n], plan.boundary) for n in local_nodes)
    assert inside / len(local_nodes) > 0.97
    sharp = 0
    for n in local_nodes:
        dirs = sorted(heading(g.nodes[n], g.nodes[m]) for m in g.adj[n])
        gaps = [(dirs[(i + 1) % len(dirs)] - dirs[i]) % (2 * math.pi) for i in range(len(dirs))] if len(dirs) > 1 else []
        sharp += any(x < math.radians(25) for x in gaps)
    assert sharp / len(local_nodes) < 0.08


def test_growth_is_deterministic(plan):
    again = grow_streets(StreetSettings(seed=4))
    assert again.graph.nodes == plan.graph.nodes and again.graph.kind == plan.graph.kind


def _right_angle_share(plan):
    g = plan.graph
    gaps = []
    for n in list(g.adj):
        if g.degree(n) < 3:
            continue
        dirs = sorted(heading(g.nodes[n], g.nodes[m]) for m in g.adj[n])
        gaps += [(dirs[(i + 1) % len(dirs)] - dirs[i]) % (2 * math.pi) for i in range(len(dirs))]
    return sum(abs(x - math.pi / 2) < math.radians(8) for x in gaps) / len(gaps)


def test_regularity_controls_the_street_pattern():
    planned = grow_streets(StreetSettings(seed=2, district_regularity=(0.95,), core_regularity=0.95, river=False))
    organic = grow_streets(StreetSettings(seed=2, district_regularity=(0.1,), core_regularity=0.1, river=False))
    assert _right_angle_share(planned) > _right_angle_share(organic) + 0.2


def test_blocks(plan):
    blocks = find_blocks(plan)
    st = block_stats(blocks)
    assert st["built"] >= 25 and st["land_ha"] > 5
    for b in blocks:
        assert signed_area(b.outline) > 0
        if b.kind == "built":
            assert b.area >= 250 and is_simple(b.land)
            assert signed_area(b.land) < signed_area(b.sidewalk) < signed_area(b.outline)
            assert all(point_in_polygon(x, y, b.outline) for x, y in b.land)


def test_faces_of_a_simple_graph():
    g = StreetGraph()
    for p, q in [((0, 0), (10, 0)), ((10, 0), (10, 10)), ((10, 10), (0, 10)), ((0, 10), (0, 0)), ((5, 0), (5, 10))]:
        g.add_street(p, q)
    bounded = [f for f in faces(g) if signed_area([g.nodes[n] for n in f]) > 0]
    assert sorted(round(signed_area([g.nodes[n] for n in f])) for f in bounded) == [50, 50]


def test_side_streets_and_blocks_keep_off_the_river():
    from urban.geom2d import point_segment_distance
    for seed in range(6):
        plan = grow_streets(StreetSettings(seed=seed))
        g, river, half = plan.graph, plan.river, plan.settings.river_width / 2
        for (a, b), kind in g.kind.items():
            if kind == "local":
                p, q = g.nodes[a], g.nodes[b]
                assert min(min(point_segment_distance(p, r0, r1), point_segment_distance(q, r0, r1),
                               point_segment_distance(r0, p, q), point_segment_distance(r1, p, q))
                           for r0, r1 in zip(river, river[1:])) >= half
        for blk in find_blocks(plan):
            if blk.kind == "built":
                assert not any(point_in_polygon(x, y, plan.river_polygon) for x, y in blk.land)
                assert not any(point_in_polygon(x, y, blk.land) for x, y in plan.river_polygon)
