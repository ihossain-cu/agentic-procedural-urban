"""Street networks that grow the way real towns do.

A town starts from an old centre. Main roads wander out from it towards the countryside, a river (if
any) is crossed only where main roads bridge it, and side streets grow from the main roads and from each
other: they continue, branch, end in T-junctions where they meet another street, and join nearby
junctions. Each district has a REGULARITY between 0 and 1:

    ~0.1  old town: short, bending streets, branches at uneven angles, small irregular blocks
    ~0.5  grown suburb: longer streets with some wander
    ~0.9  planned extension: a grid aligned with its main road, still interrupted by older streets,
          the river and the town edge

Blocks are not drawn; they are whatever the streets enclose (see urban.blocks). The network is a planar
graph: every crossing is a junction.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

from .geom2d import (Point, Polygon, add, angle_diff, centroid, cross, dist, heading, mul, oriented_box,
                     point_in_polygon, point_segment_distance, polyline_buffer, segment_intersection, signed_area,
                     sub, unit)

WIDTH = {"main": 16.0, "local": 10.0}       # carriageway width (m)


class StreetGraph:
    """A planar straight-line graph with a spatial hash. Adding a street splits it, and any street it
    crosses, at the crossing points, so every crossing is a junction."""

    def __init__(self, cell: float = 60.0):
        self.nodes: list[Point] = []
        self.adj: dict[int, set[int]] = defaultdict(set)
        self.kind: dict[tuple[int, int], str] = {}
        self.cell = cell
        self.grid: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self.node_grid: dict[tuple[int, int], list[int]] = defaultdict(list)

    # ------------------------------------------------------------ basics
    @staticmethod
    def key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def _cells(self, p: Point, q: Point, pad: float = 0.0):
        c = self.cell
        x0, x1 = sorted((p[0], q[0]))
        y0, y1 = sorted((p[1], q[1]))
        for i in range(int(math.floor((x0 - pad) / c)), int(math.floor((x1 + pad) / c)) + 1):
            for j in range(int(math.floor((y0 - pad) / c)), int(math.floor((y1 + pad) / c)) + 1):
                yield i, j

    def add_node(self, p: Point) -> int:
        self.nodes.append((float(p[0]), float(p[1])))
        k = len(self.nodes) - 1
        self.node_grid[(int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))].append(k)
        return k

    def _link(self, a: int, b: int, kind: str):
        if a == b:
            return
        k = self.key(a, b)
        if k in self.kind:
            if kind == "main":
                self.kind[k] = "main"
            return
        self.adj[a].add(b)
        self.adj[b].add(a)
        self.kind[k] = kind
        for c in self._cells(self.nodes[a], self.nodes[b]):
            self.grid[c].add(k)

    def remove_edge(self, a: int, b: int):
        k = self.key(a, b)
        if k not in self.kind:
            return
        del self.kind[k]
        self.adj[a].discard(b)
        self.adj[b].discard(a)
        for c in self._cells(self.nodes[a], self.nodes[b]):
            self.grid[c].discard(k)

    def edges_near(self, p: Point, q: Point, pad: float = 0.0) -> set[tuple[int, int]]:
        out = set()
        for c in self._cells(p, q, pad):
            out |= self.grid.get(c, set())
        return out

    def nodes_near(self, p: Point, r: float) -> list[int]:
        out = []
        for c in self._cells(p, p, r):
            out += [k for k in self.node_grid.get(c, []) if dist(self.nodes[k], p) <= r]
        return out

    def degree(self, n: int) -> int:
        return len(self.adj[n])

    def edge_count(self) -> int:
        return len(self.kind)

    def length(self, kind: str | None = None) -> float:
        return sum(dist(self.nodes[a], self.nodes[b]) for (a, b), k in self.kind.items() if kind in (None, k))

    # ------------------------------------------------------------ queries
    def first_hit(self, p: Point, q: Point, ignore_nodes: set[int] = frozenset()):
        """The first existing street that segment p-q crosses: (t, point, edge) or None."""
        best = None
        for (a, b) in self.edges_near(p, q):
            if a in ignore_nodes or b in ignore_nodes:
                continue
            hit = segment_intersection(p, q, self.nodes[a], self.nodes[b])
            if hit and 1e-6 < hit[0] and (best is None or hit[0] < best[0]):
                t, u = hit
                pt = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                best = (t, pt, (a, b), u)
        return best

    def clearance(self, p: Point, r: float, ignore_nodes: set[int] = frozenset()) -> float:
        """Distance from p to the nearest street not touching ignore_nodes (capped at r)."""
        best = r
        for (a, b) in self.edges_near(p, p, r):
            if a in ignore_nodes or b in ignore_nodes:
                continue
            best = min(best, point_segment_distance(p, self.nodes[a], self.nodes[b]))
        return best

    def min_angle_at(self, n: int, direction: float) -> float:
        """Smallest angle between a new street leaving node n in `direction` and the streets already there."""
        return min((angle_diff(direction, heading(self.nodes[n], self.nodes[m])) for m in self.adj[n]),
                   default=math.pi)

    # ------------------------------------------------------------ editing
    def split_edge(self, a: int, b: int, p: Point) -> int:
        kind = self.kind[self.key(a, b)]
        for n in (a, b):
            if dist(self.nodes[n], p) < 0.5:
                return n
        m = self.add_node(p)
        self.remove_edge(a, b)
        self._link(a, m, kind)
        self._link(m, b, kind)
        return m

    def snap_node(self, p: Point, eps: float = 0.5) -> int:
        near = self.nodes_near(p, eps)
        if near:
            return min(near, key=lambda k: dist(self.nodes[k], p))
        for (a, b) in self.edges_near(p, p, eps):
            if point_segment_distance(p, self.nodes[a], self.nodes[b]) < eps:
                return self.split_edge(a, b, p)
        return self.add_node(p)

    def add_street(self, p: Point, q: Point, kind: str = "local") -> list[int]:
        """Add segment p-q, splitting it and every street it crosses; returns the nodes along it."""
        a = self.snap_node(p)
        b = self.snap_node(q)
        if a == b:
            return [a]
        pa, pb = self.nodes[a], self.nodes[b]
        hits = []
        for (u, v) in self.edges_near(pa, pb):
            if a in (u, v) or b in (u, v):
                continue
            hit = segment_intersection(pa, pb, self.nodes[u], self.nodes[v])
            if hit and 1e-6 < hit[0] < 1 - 1e-6:
                hits.append((hit[0], (u, v)))
        chain = [a]
        for t, (u, v) in sorted(hits):
            if self.key(u, v) not in self.kind:      # already split by an earlier crossing at the same point
                continue
            pt = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
            m = self.split_edge(u, v, pt)
            if m != chain[-1]:
                chain.append(m)
        chain.append(b)
        for x, y in zip(chain, chain[1:]):
            self._link(x, y, kind)
        return chain

    def add_polyline(self, pts: list[Point], kind: str) -> list[int]:
        chain = []
        for p, q in zip(pts, pts[1:]):
            part = self.add_street(p, q, kind)
            chain += part if not chain else part[1:]
        return chain

    def prune_dead_ends(self, keep_kinds=("main",)) -> int:
        """Remove streets that lead nowhere (repeatedly), except main roads, which lead out of town."""
        removed = 0
        stack = [n for n in self.adj if self.degree(n) == 1]
        while stack:
            n = stack.pop()
            if self.degree(n) != 1:
                continue
            m = next(iter(self.adj[n]))
            if self.kind[self.key(n, m)] in keep_kinds:
                continue
            self.remove_edge(n, m)
            removed += 1
            if self.degree(m) == 1:
                stack.append(m)
        return removed

    def edges(self):
        for (a, b), k in self.kind.items():
            yield self.nodes[a], self.nodes[b], k


# ---------------------------------------------------------------- the town plan

@dataclass
class StreetSettings:
    radius: float = 420.0                   # rough town radius (m); the edge is irregular
    main_roads: tuple[int, int] = (4, 6)    # how many roads lead out of town
    river: bool = True
    river_width: float = 26.0
    core_radius: float = 0.3                # old-town radius, as a fraction of the town radius
    block_core: float = 45.0                # typical street spacing in the old town (m)
    block_outer: float = 85.0               # ... at the town edge
    district_regularity: tuple[float, ...] = (0.15, 0.5, 0.9)   # drawn for each sector between main roads
    core_regularity: float = 0.1
    seed: int = 0
    max_streets: int = 4000
    # optional controls used by city specifications (None or empty = random)
    district_bearings: tuple = ()           # ((bearing_rad, regularity), ...): a district in that direction
    river_angle: float | None = None        # direction of flow (radians; 0 = east, pi/2 = north)
    river_offset: float | None = None       # distance of the river from the centre, as a fraction of the radius


@dataclass
class StreetPlan:
    graph: StreetGraph
    centre: Point
    boundary: Polygon
    river: list[Point] | None
    river_polygon: Polygon | None
    sectors: list[dict]                     # {"from", "to" (angles), "regularity", "orientation"}
    settings: StreetSettings
    stats: dict = field(default_factory=dict)
    terrain: tuple | None = None            # (Heightfield, River, distance to river) the streets grew on
    waterfront: object = None               # urban.waterfront.Waterfront: the harbour street and quay lines

    def regularity_at(self, p: Point) -> float:
        return regularity_at(self, p)


def _boundary(rng: random.Random, centre: Point, R: float, n: int = 48) -> Polygon:
    """An irregular town edge: a circle with smooth random bulges."""
    waves = [(rng.uniform(0.05, 0.12), k, rng.uniform(0, 2 * math.pi)) for k in (2, 3, 5)]
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        r = R * (1 + sum(amp * math.sin(k * a + ph) for amp, k, ph in waves))
        pts.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)))
    return pts


def _wander(rng: random.Random, start: Point, ang: float, step: float, stop, turn_sd: float, max_steps: int = 200,
            river: list[Point] | None = None, clear: float = 30.0, hf=None, max_grade: float = 0.07, blocked=None,
            end_at=None):
    """A road that keeps its general direction but bends: a smoothed random walk of the heading.
    Near a river it either crosses it squarely (a bridge) or keeps away from the bank; it never runs
    along the water. On terrain (hf) it bends up to about 60 degrees off its direction to stay under
    max_grade, as roads climb a hillside; it ends where `blocked` (the sea) begins, on the harbour street
    when end_at(p, q) finds where the last step crosses it."""
    pts, p, h, drift = [start], start, ang, 0.0
    for _ in range(max_steps):
        drift = 0.7 * drift + rng.gauss(0, turn_sd)
        h += drift
        h = ang + max(-0.4, min(0.4, h - ang))     # keep the general direction: roads to different places
        if hf is not None:
            ahead = lambda a_: (p[0] + step * math.cos(a_), p[1] + step * math.sin(a_))
            if hf.grade(p, ahead(h)) > max_grade:
                cands = [ang + 0.1 * k for k in range(-11, 12)]
                ok = [c for c in cands if hf.grade(p, ahead(c)) <= max_grade]
                h = min(ok, key=lambda c: abs(c - h)) if ok else min(cands, key=lambda c: hf.grade(p, ahead(c)))
                drift = 0.0
        if river:
            i = min(range(len(river) - 1), key=lambda k: point_segment_distance(p, river[k], river[k + 1]))
            d = point_segment_distance(p, river[i], river[i + 1])
            if d < clear + step:
                flow = heading(river[i], river[i + 1])
                along = angle_diff(h, flow)
                if min(along, math.pi - along) < math.radians(50):
                    # turn to cross at a right angle on the side we are heading to, or away from the bank
                    side = 1 if cross(sub(river[i + 1], river[i]), sub(p, river[i])) > 0 else -1
                    toward = flow - side * math.pi / 2
                    h = toward if angle_diff(toward, ang) < math.radians(80) else flow + side * math.pi / 2
                    ang, drift = h, 0.0              # the road's direction after the bridge (or the bank)
        p = (p[0] + step * math.cos(h), p[1] + step * math.sin(h))
        if blocked is not None and blocked(p):
            if end_at is not None:
                x = end_at(pts[-1], p)
                if x is not None and dist(x, pts[-1]) > 1.0:
                    pts.append(x)
            break
        pts.append(p)
        if stop(p):
            break
    return pts


def _river(rng: random.Random, centre: Point, R: float, angle: float | None = None,
           offset: float | None = None) -> list[Point]:
    """A meandering river across the whole town that passes beside the centre, never through it:
    a straight course offset from the centre, plus a few smooth bends of bounded size."""
    ang = rng.uniform(0, math.pi) if angle is None else angle
    side = rng.choice((-1, 1))
    off = (rng.uniform(0.2, 0.32) if offset is None else offset) * R
    u, n = unit(ang), unit(ang + math.pi / 2)
    bends = [(rng.uniform(0.03, 0.06) * R, rng.uniform(1.0, 2.2), rng.uniform(0, 2 * math.pi)) for _ in range(3)]
    pts = []
    for k in range(int(3.2 * R / 20) + 1):
        t = -1.6 * R + 20 * k
        m = sum(amp * math.sin(f * t / R * math.pi + ph) for amp, f, ph in bends)
        o = side * off + m
        pts.append((centre[0] + u[0] * t + n[0] * o, centre[1] + u[1] * t + n[1] * o))
    gap = min(point_segment_distance(centre, a, b) for a, b in zip(pts, pts[1:]))
    if gap < 0.18 * R:                                   # the old centre stands back from the bank
        shift = mul(n, side * (0.18 * R - gap))
        pts = [add(p, shift) for p in pts]
    return pts


def _lay_grid(plan: "StreetPlan", sec: dict, rng: random.Random, outside, crosses_river, step: float = 5.0) -> int:
    """Lay a planned grid over one district: parallel streets in two directions at the district's
    spacing, kept to where the district is fully planned, inside the town and clear of the river."""
    g, st = plan.graph, plan.settings
    R = st.radius
    theta = sec["orientation"]
    # rectangular blocks, as planned extensions have: two rows of lots deep (about 72 m between street
    # centre lines) and longer the other way
    depth_sp, length_sp = 72.0, 72.0 * rng.uniform(1.6, 2.0)

    def member(p):
        # from the edge of the old town outwards, so the grid joins the town instead of floating beyond it
        return (_sector_of(plan.sectors, heading(plan.centre, p)) is sec
                and dist(p, plan.centre) > st.core_radius * R + 10.0 and not outside(p))

    added = 0
    for ang, sp in ((theta, depth_sp), (theta + math.pi / 2, length_sp)):
        u, n = unit(ang), unit(ang + math.pi / 2)
        off0 = rng.uniform(0, sp)
        for k in range(-int(1.6 * R / sp) - 1, int(1.6 * R / sp) + 2):
            o = add(plan.centre, mul(n, off0 + k * sp))
            run = []
            t = -1.6 * R
            while t <= 1.6 * R:
                p = add(o, mul(u, t))
                ok = member(p) and not (run and crosses_river(run[-1], p))
                if ok:
                    run.append(p)
                if (not ok or t + step > 1.6 * R) and len(run) >= 2:
                    if dist(run[0], run[-1]) >= 0.6 * sp:
                        g.add_street(run[0], run[-1], "local")
                        added += 1
                    run = [] if not ok else run
                if not ok:
                    run = []
                t += step
    return added


def near_river(river: list[Point] | None, p: Point, q: Point, clearance: float) -> bool:
    """Does street p-q cross the river or come within `clearance` of its centre line?"""
    if not river:
        return False
    for a, b in zip(river, river[1:]):
        if segment_intersection(p, q, a, b):
            return True
        if min(point_segment_distance(p, a, b), point_segment_distance(q, a, b),
               point_segment_distance(a, p, q), point_segment_distance(b, p, q)) < clearance:
            return True
    return False


def _sector_of(sectors: list[dict], ang: float) -> dict:
    for s in sectors:
        span = (s["to"] - s["from"]) % (2 * math.pi)
        if (ang - s["from"]) % (2 * math.pi) <= span:
            return s
    return sectors[-1]


def regularity_at(plan: StreetPlan, p: Point) -> float:
    c, R = plan.centre, plan.settings.radius
    r = dist(p, c)
    core = plan.settings.core_radius * R
    sec = _sector_of(plan.sectors, heading(c, p))
    if r < core:
        return plan.settings.core_regularity
    w = min(1.0, (r - core) / (0.12 * R))                # blend out of the old town
    return plan.settings.core_regularity * (1 - w) + sec["regularity"] * w


def base_spacing(plan: StreetPlan, p: Point) -> float:
    """Street spacing for the distance from the centre: tight in the middle, looser towards the edge."""
    st = plan.settings
    f = min(1.0, dist(p, plan.centre) / st.radius)
    return st.block_core + (st.block_outer - st.block_core) * f ** 1.2


def character_scale(reg: float) -> float:
    """Old towns have small blocks, suburbs large ones, planned grids in between (x street spacing)."""
    pts = [(0.0, 0.8), (0.12, 0.8), (0.5, 1.3), (0.92, 1.0), (1.0, 1.0)]
    for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
        if reg <= r1:
            return v0 + (v1 - v0) * (reg - r0) / (r1 - r0)
    return 1.0


def _spacing(plan: StreetPlan, p: Point) -> float:
    return base_spacing(plan, p) * character_scale(regularity_at(plan, p))


def grow_streets(settings: StreetSettings | None = None, terrain=None, terrain_seed: int = 0,
                 waterfront=None) -> StreetPlan:
    """Grow the town's streets. With terrain (urban.terrain.TerrainSettings) the ground is made first, from
    the same centre, edge and river, and streets steer to keep their grades low; coastal towns stop at the
    shore. Without it nothing differs from a flat town. With a waterfront (urban.waterfront.
    WaterfrontSettings, coastal towns only) a harbour street runs along the shore first: main roads end on
    it, side streets run down to it, and nothing is built on its sea side."""
    st = settings or StreetSettings()
    rng = random.Random(st.seed)
    R = st.radius
    centre = (rng.uniform(-0.1, 0.1) * R, rng.uniform(-0.1, 0.1) * R)
    boundary = _boundary(rng, centre, R)
    g = StreetGraph()

    river = _river(rng, centre, R, st.river_angle, st.river_offset) if st.river else None
    river_poly = polyline_buffer(river, st.river_width / 2) if river else None

    hf, tset, sea, aware = None, None, None, False
    if terrain is not None:
        from .terrain import SHORE, country_extent, natural_terrain
        stub = StreetPlan(g, centre, boundary, river, river_poly, [], st)
        tset = natural_terrain(stub, terrain, country_extent(boundary), terrain_seed)
        hf = tset[0]
        aware = terrain.slope_aware
        if terrain.kind == "coastal":
            sea = lambda p: hf(*p) < SHORE
    wf = None
    if waterfront is not None:
        if terrain is None or terrain.kind != "coastal":
            raise ValueError("a waterfront needs a coastal town (terrain kind coastal)")
        from .waterfront import STREET_KIND, plan_waterfront
        wf = plan_waterfront(waterfront, hf, tset[2], st.river_width / 2, boundary, terrain.coast, R)
    if wf is not None:
        g.add_polyline(wf.street, STREET_KIND)
        on_land = sea
        sea = lambda p: on_land(p) or wf.seaward(p)
        road_stop = lambda p: on_land(p) or wf.road_blocked(p)

    def outside(p):
        return not point_in_polygon(p[0], p[1], boundary) or (sea is not None and sea(p))

    def too_steep(p, q):
        return aware and hf.grade(p, q) > terrain.hard_grade

    def crosses_river(p, q):
        return near_river(river, p, q, st.river_width / 2 + 4.0)

    # main roads: out from the centre, evenly spread but not exactly; they bridge the river
    n_main = rng.randint(*st.main_roads)
    base = rng.uniform(0, 2 * math.pi)
    if st.district_bearings:          # centre a whole sector on the first requested district: it gets room
        base = st.district_bearings[0][0] + math.pi / n_main + rng.uniform(-0.1, 0.1)
    angles = sorted((base + 2 * math.pi * k / n_main + rng.uniform(-0.15, 0.15)) % (2 * math.pi) for k in range(n_main))
    mains = []
    for a in angles:
        pts = _wander(rng, centre, a, 40.0, lambda p: dist(p, centre) > 1.15 * R and outside(p), turn_sd=0.06,
                      river=river, clear=st.river_width / 2 + 15, hf=hf if aware else None,
                      max_grade=terrain.max_main_grade if aware else 0.07, blocked=sea if wf is None else road_stop,
                      end_at=wf.road_end if wf is not None else None)
        if len(pts) < 2:
            continue
        g.add_polyline(pts, "main")
        mains.append(pts)

    banks = []
    if wf is not None and river:                  # streets along the river mouth, harbour street to main road
        from .waterfront import river_bank_streets
        banks = river_bank_streets(wf, river, st.river_width / 2, g, boundary, R)
        for pts in banks:
            g.add_polyline(pts, "local")

    # districts: the sectors between consecutive main roads, each with its own regularity and grid direction
    sectors = []
    for i, a in enumerate(angles):
        b = angles[(i + 1) % n_main]
        mid_pts = mains[i]
        k = min(len(mid_pts) - 1, max(1, int(len(mid_pts) * 0.6)))
        orient = heading(mid_pts[k - 1], mid_pts[k])         # planned grids align with their main road
        sectors.append({"from": a, "to": b, "regularity": rng.choice(st.district_regularity), "orientation": orient})
    def mid(s_):
        return s_["from"] + ((s_["to"] - s_["from"]) % (2 * math.pi)) / 2

    def span(s_):
        return (s_["to"] - s_["from"]) % (2 * math.pi)

    def room(s_):
        """Share of the sector's ring beyond the old town that is buildable: in town, off the river."""
        ok = n = 0
        for i in range(6):
            a = s_["from"] + span(s_) * (i + 0.5) / 6
            for j in range(8):
                p = add(centre, mul(unit(a), R * (st.core_radius + (1 - st.core_radius) * (j + 0.5) / 8)))
                n += 1
                ok += not outside(p) and not near_river(river, p, p, st.river_width / 2 + 25.0)
        return ok / n

    taken = set()
    for bearing, reg in st.district_bearings:                # requested districts: the sector facing that way,
        free = [s_ for s_ in sectors if id(s_) not in taken] or sectors   # preferring room to build
        sec = min(free, key=lambda s_: angle_diff(bearing, mid(s_)) - 0.6 * span(s_) * room(s_))
        sec["regularity"] = reg
        taken.add(id(sec))
    plan = StreetPlan(g, centre, boundary, river, river_poly, sectors, st, terrain=tset, waterfront=wf)

    # planned districts are laid out at once: a grid of streets across the district, aligned with its road
    # (on a slope, with the contours instead: the closely spaced streets run level, the others climb)
    for sec in sectors:
        if sec["regularity"] > 0.8:
            if aware:
                m = add(centre, mul(unit(mid(sec)), R * (st.core_radius + 1) / 2))
                down = hf.downhill(m)
                if hf.grade(m, add(m, mul(unit(down), 30.0))) > 0.03:
                    sec["orientation"] = down + math.pi / 2
            _lay_grid(plan, sec, rng, outside, crosses_river)

    # growth: proposals spread outwards from the centre (a priority queue ordered by distance)
    queue: list = []
    counter = 0

    def propose(node: int, ang: float, depth: int):
        nonlocal counter
        counter += 1
        heapq.heappush(queue, (dist(g.nodes[node], centre) + rng.uniform(0, 30), counter, node, ang, depth))

    for pts in mains + ([wf.street] if wf is not None else []) + banks:   # and from the waterfront streets
        chain = [g.snap_node(p) for p in pts]
        since = {1: 0.0, -1: 0.0}                      # distance along the road since the last side street
        for k, n in enumerate(chain):
            p = g.nodes[n]
            if k == 0:
                continue
            step = dist(g.nodes[chain[k - 1]], p)
            if outside(p):
                continue
            h = heading(g.nodes[chain[k - 1]], p)
            sp = _spacing(plan, p)
            for side in (1, -1):
                since[side] += step
                if since[side] >= sp * rng.uniform(0.55, 0.9):
                    propose(n, h + side * math.pi / 2 + rng.gauss(0, 0.15), 0)
                    since[side] = 0.0

    added = 0
    while queue and added < st.max_streets:
        _, _, node, ang, depth = heapq.heappop(queue)
        p = g.nodes[node]
        reg = regularity_at(plan, p)
        sec = _sector_of(sectors, heading(centre, p))
        sp = _spacing(plan, p)
        # direction: planned districts snap to their grid, organic ones wander
        if reg > 0.6:
            grid = sec["orientation"]
            k = round((ang - grid) / (math.pi / 2))
            ang = grid + k * math.pi / 2 + rng.gauss(0, math.radians(2 + 8 * (1 - reg)))
        else:
            ang += rng.gauss(0, math.radians(4 + 22 * (1 - reg)))
        length = sp * rng.uniform(1 - 0.4 * (1 - reg), 1 + 0.4 * (1 - reg))
        q = (p[0] + length * math.cos(ang), p[1] + length * math.sin(ang))
        if aware and hf.grade(p, q) > terrain.max_grade:
            if reg > 0.6:                                             # grids keep their direction
                if hf.grade(p, q) > terrain.hard_grade:
                    continue
            else:                                                     # organic streets turn along the slope
                for d in (15, -15, 30, -30, 45, -45, 60, -60):
                    a2 = ang + math.radians(d)
                    q2 = (p[0] + length * math.cos(a2), p[1] + length * math.sin(a2))
                    if hf.grade(p, q2) <= terrain.max_grade:
                        ang, q = a2, q2
                        break
                else:
                    continue

        seaward = False
        if outside(q) or crosses_river(p, q):
            # towards the sea: it may still end on the harbour street, in a T-junction
            if wf is None or crosses_river(p, q) or wf.street_hit(p, q) is None:
                continue
            seaward = True
        if g.min_angle_at(node, ang) < math.radians(35):
            continue
        ignore = {node} | g.adj[node]
        end, connects = q, None
        hit = g.first_hit(p, q, {node})
        if hit:                                                       # meets a street: T-junction
            t, pt, (u, v), _ = hit
            cross_ang = angle_diff(ang, heading(g.nodes[u], g.nodes[v]))
            if min(cross_ang, math.pi - cross_ang) < math.radians(35) or t * length < 0.35 * sp:
                continue
            end, connects = pt, "street"
        else:
            near = [n for n in g.nodes_near(q, 0.4 * sp) if n not in ignore]
            if near:                                                  # joins a nearby junction
                m = min(near, key=lambda n: dist(g.nodes[n], q))
                h2 = heading(p, g.nodes[m])
                if (dist(p, g.nodes[m]) > 0.4 * sp and g.min_angle_at(m, h2 + math.pi) > math.radians(35)
                        and not g.first_hit(p, g.nodes[m], {node, m})):
                    end, connects = g.nodes[m], "node"
            if connects is None and g.clearance(q, 0.55 * sp, ignore) < 0.55 * sp:
                continue                                              # too close to a parallel street
            mid = ((p[0] + end[0]) / 2, (p[1] + end[1]) / 2)
            if connects is None and g.clearance(mid, 0.45 * sp, ignore) < 0.45 * sp:
                continue
        if seaward and connects != "street":
            continue
        if connects and crosses_river(p, end):
            continue
        if connects and too_steep(p, end):
            continue
        chain = g.add_street(p, end, "local")
        added += 1
        tip = chain[-1]
        h = heading(p, g.nodes[tip])
        if connects:
            if connects == "street" and rng.random() < 0.25 + 0.55 * reg:   # carry on across: a crossroads
                propose(tip, h, depth + 1)
            continue
        cont = 0.92 - 0.25 * (1 - reg) * (depth > 6)
        if rng.random() < cont:
            propose(tip, h, depth + 1)
        branch = 0.25 + 0.35 * reg
        for side in (1, -1):
            if rng.random() < branch:
                off = math.pi / 2 if reg > 0.6 else rng.uniform(math.radians(55), math.radians(125))
                propose(tip, h + side * off, depth + 1)

    removed = g.prune_dead_ends()
    cuts = infill(plan, rng, too_steep=too_steep if aware else None)
    plan.stats = {"main_roads": n_main, "streets_added": added, "dead_ends_removed": removed, "infill_streets": cuts,
                  "edges": g.edge_count(), "junctions": sum(1 for n in list(g.adj) if g.degree(n) >= 3),
                  "length_km": round(g.length() / 1000, 2), "main_km": round(g.length("main") / 1000, 2),
                  "sector_regularity": [round(s["regularity"], 2) for s in sectors]}
    if wf is not None:
        from .waterfront import trim_to_town
        trim_to_town(wf, g)
        plan.stats["harbour_street_km"] = round(sum(dist(a, b) for a, b in zip(wf.street, wf.street[1:])) / 1000, 2)
    return plan


# ---------------------------------------------------------------- faces and infill

def faces(g: StreetGraph) -> list[list[int]]:
    """All faces of the planar graph as node cycles; bounded faces are counter-clockwise."""
    order = {}
    for v, nbrs in g.adj.items():
        if nbrs:
            order[v] = sorted(nbrs, key=lambda w: heading(g.nodes[v], g.nodes[w]))
    seen, out = set(), []
    for u in order:
        for v in order[u]:
            if (u, v) in seen:
                continue
            cycle, a, b = [], u, v
            while (a, b) not in seen:
                seen.add((a, b))
                cycle.append(a)
                nb = order[b]
                i = nb.index(a)
                a, b = b, nb[(i - 1) % len(nb)]          # turn as far right as possible -> face on the left
            out.append(cycle)
    return out


def _cut(poly: Polygon, a: Point, d: Point):
    """The chord of poly along the line through a (inside poly) with direction d: (p, q, edge_p, edge_q)."""
    hits = []
    for i in range(len(poly)):
        e0, e1 = poly[i], poly[(i + 1) % len(poly)]
        r = sub(e1, e0)
        den = cross(d, r)
        if abs(den) < 1e-9:
            continue
        w = sub(e0, a)
        s_line = cross(w, r) / den
        u = cross(w, d) / den
        if 0 <= u <= 1:
            hits.append((s_line, i))
    below = [h for h in hits if h[0] < 0]
    above = [h for h in hits if h[0] > 0]
    if not below or not above:
        return None
    s0, i0 = max(below)
    s1, i1 = min(above)
    return add(a, mul(d, s0)), add(a, mul(d, s1)), i0, i1


def infill(plan: StreetPlan, rng: random.Random, rounds: int = 6, max_block_width: float = 95.0, too_steep=None) -> int:
    """Split blocks that are too big for their district with a new street across the middle, the way
    large plots get divided as a town densifies. Organic districts cut at uneven angles and positions,
    planned ones follow their grid."""
    g = plan.graph
    cuts = 0
    for _ in range(rounds):
        changed = False
        for cyc in faces(g):
            if len(set(cyc)) != len(cyc):
                continue
            poly = [g.nodes[n] for n in cyc]
            A = signed_area(poly)
            if A <= 0:
                continue
            c = centroid(poly)
            if not point_in_polygon(c[0], c[1], poly) or not point_in_polygon(c[0], c[1], plan.boundary):
                continue
            if plan.river_polygon and point_in_polygon(c[0], c[1], plan.river_polygon):
                continue
            sp = _spacing(plan, c)
            target = (1.15 * sp + WIDTH["local"]) ** 2
            centre, ang, L, W = oriented_box(poly)
            wide = W > max_block_width                    # deeper than two rows of lots: a street down the middle
            if A < 1.6 * target and not wide:
                continue
            reg = regularity_at(plan, c)
            if wide:
                ang = ang + math.pi / 2                   # cut parallel to the long side
                L, W = W, L
            cut_ang = ang + math.pi / 2 + rng.gauss(0, math.radians(3 + 15 * (1 - reg)))
            if reg > 0.6:
                grid = _sector_of(plan.sectors, heading(plan.centre, c))["orientation"]
                k = round((cut_ang - grid) / (math.pi / 2))
                cand = grid + k * math.pi / 2
                if angle_diff(cand, cut_ang) < math.radians(25):
                    cut_ang = cand
            a = add(centre, mul(unit(ang), rng.uniform(-0.15, 0.15) * L))
            if not point_in_polygon(a[0], a[1], poly):
                continue
            chord = _cut(poly, a, unit(cut_ang))
            if not chord:
                continue
            p, q, i0, i1 = chord
            ok = not near_river(plan.river, p, q, plan.settings.river_width / 2 + 4.0)
            for pt, i in ((p, i0), (q, i1)):
                e0, e1 = poly[i], poly[(i + 1) % len(poly)]
                x = angle_diff(cut_ang, heading(e0, e1))
                if min(x, math.pi - x) < math.radians(40):
                    ok = False
            if not ok or dist(p, q) < 0.5 * sp or (too_steep is not None and too_steep(p, q)):
                continue
            p = min((poly[i0], poly[(i0 + 1) % len(poly)], p), key=lambda v: dist(v, p) if v is p else dist(v, p) + 0.12 * sp)
            q = min((poly[i1], poly[(i1 + 1) % len(poly)], q), key=lambda v: dist(v, q) if v is q else dist(v, q) + 0.12 * sp)
            g.add_street(p, q, "local")
            cuts += 1
            changed = True
        if not changed:
            break
    return cuts
