"""Street furniture and squares: lamps, benches, bollards, fountains, monuments, market stalls, and the
fences, walls, hedges and railings along lot fronts and park edges.

Two kinds of geometry, as elsewhere in a scene:

    shared meshes   lamps, benches, bollards, centrepieces and stalls are raw meshes in local
                    coordinates (base at the origin, +z up, front facing -y), placed as instances, so
                    a town of a thousand lamps holds one lamp mesh per style
    one world mesh  fences, walls, hedges and railings follow each lot's frontage and the ground, so
                    they are built in world coordinates as one raw mesh (source kind "boundaries"), as
                    the bridges and quay walls are

The LLM chooses three words (CitySpec.streetscape: furniture, boundaries, square); every size, spacing
and position is here. Everything is plain Python and draws from its own random numbers, so turning
furniture or boundaries on does not move any building or tree.
"""

from __future__ import annotations

import math
import random

from .bridges import _Mesh
from .geom2d import Point, Polygon, add, dist, heading, mul, point_in_polygon, point_segment_distance, signed_area, unit

FURNITURE = ("none", "some", "full")
BOUNDARIES = ("none", "auto", "fences", "hedges", "walls")
SQUARES = ("none", "plain", "fountain", "monument", "market")

COLORS = {"metal": "#34383b", "light": "#f1e4b3", "wood": "#8a6440", "stone": "#bab2a3", "plinth": "#9d978c",
          "water": "#6f9fc4", "leaf": "#4d7838", "fence": "#e9e5da", "railing": "#2c3033",
          "canvas": ("#b5463a", "#3d6e8f", "#d9a441")}

LAMP_SPACING = 24.0          # along a street, two street-tree spacings, half-way between the trees (m)
LAMP_KERB = 0.6              # from the carriageway edge to the lamp post (m)
BENCH_SPACING = {"park": 32.0, "shore": 30.0}
BENCH_INSET = 2.5            # park benches stand this far inside the park edge, facing in (m)
CLEAR_OF_TREES = 1.5         # no furniture this close to a tree trunk (m)

# boundaries: (height, thickness, post spacing) in metres
WALL = (0.9, 0.35)
HEDGE = (1.1, 0.8)
FENCE = (1.0, 2.0)           # picket fence: height, post spacing
RAILING = (1.1, 2.5)         # park railings: height, post spacing
GATE = 1.4                   # gap left in a boundary for a path or a gate (m)
FRONT_INSET = 0.25           # boundaries stand this far inside the lot's frontage (m)

SQUARE_AREA = (1200.0, 6500.0)   # land of a centre block that can become the main square (m^2)
FOUNTAIN_R = 4.0
STALL = (3.0, 2.2)           # market stall: width, depth (m)


# ------------------------------------------------------------------ shared meshes (local coordinates)

def _ring(cx: float, cy: float, r: float, n: int, phase: float = 0.0) -> list[Point]:
    """A regular n-gon, counter-clockwise."""
    return [(cx + r * math.cos(phase + 2 * math.pi * i / n), cy + r * math.sin(phase + 2 * math.pi * i / n))
            for i in range(n)]


def _rect(cx: float, cy: float, w: float, d: float) -> list[Point]:
    return [(cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2)]


def _prism(m: _Mesh, base: list[Point], z0: float, z1: float, mat: int, top: list[Point] | None = None) -> None:
    """A closed prism (or frustum, when `top` is a smaller copy of the base) from z0 to z1. The base must
    be convex; side faces point away from its centre."""
    top = top or base
    cx = sum(p[0] for p in base) / len(base)
    cy = sum(p[1] for p in base) / len(base)
    m.face([(p[0], p[1], z0) for p in base], mat, (0, 0, -1))
    m.face([(p[0], p[1], z1) for p in top], mat, (0, 0, 1))
    n = len(base)
    for i in range(n):
        j = (i + 1) % n
        mx = (base[i][0] + base[j][0] + top[i][0] + top[j][0]) / 4 - cx
        my = (base[i][1] + base[j][1] + top[i][1] + top[j][1]) / 4 - cy
        m.face([(base[i][0], base[i][1], z0), (base[j][0], base[j][1], z0),
                (top[j][0], top[j][1], z1), (top[i][0], top[i][1], z1)], mat, (mx, my, 0))


def _scaled(poly: list[Point], k: float, cx: float = 0.0, cy: float = 0.0) -> list[Point]:
    return [(cx + (p[0] - cx) * k, cy + (p[1] - cy) * k) for p in poly]


def _raw(m: _Mesh, mats: list[tuple[str, str]], kind: str) -> dict:
    xs = [v[0] for v in m.verts]
    ys = [v[1] for v in m.verts]
    zs = [v[2] for v in m.verts]
    bbox = [round(min(xs), 3), round(max(xs), 3), round(min(ys), 3), round(max(ys), 3), round(min(zs), 3),
            round(max(zs), 3)]
    return {"verts": m.verts, "faces": m.faces, "face_materials": m.fm,
            "materials": [{"role": r, "color": c} for r, c in mats], "bbox": bbox,
            "radius": round(max(abs(b) for b in bbox[:4]), 3),
            "source": {"generator": "urban", "kind": "furniture", "type": kind}}


def lamp_mesh(style: str) -> dict:
    """lantern: a cast-iron post with a lantern (old town, 3.9 m); pole: a 7 m street light whose arm
    reaches out over the street (local -y)."""
    m = _Mesh()
    if style == "lantern":
        _prism(m, _ring(0, 0, 0.2, 8, math.pi / 8), 0.0, 0.45, 0)
        _prism(m, _ring(0, 0, 0.065, 8, math.pi / 8), 0.45, 3.2, 0, _ring(0, 0, 0.05, 8, math.pi / 8))
        _prism(m, _ring(0, 0, 0.16, 4, math.pi / 4), 3.2, 3.3, 0)
        _prism(m, _ring(0, 0, 0.17, 4, math.pi / 4), 3.3, 3.72, 1, _ring(0, 0, 0.21, 4, math.pi / 4))
        _prism(m, _ring(0, 0, 0.25, 4, math.pi / 4), 3.72, 3.9, 0, _ring(0, 0, 0.04, 4, math.pi / 4))
    elif style == "pole":
        _prism(m, _ring(0, 0, 0.15, 8, math.pi / 8), 0.0, 0.6, 0)
        _prism(m, _ring(0, 0, 0.075, 8, math.pi / 8), 0.6, 7.0, 0, _ring(0, 0, 0.05, 8, math.pi / 8))
        _prism(m, _rect(0, -0.8, 0.08, 1.6), 6.85, 6.95, 0)                # the arm, out over the street
        _prism(m, _rect(0, -1.75, 0.28, 0.6), 6.78, 6.98, 0)               # the head
        _prism(m, _rect(0, -1.75, 0.22, 0.5), 6.74, 6.78, 1)               # its light, underneath
    else:
        raise ValueError(f"lamp style must be lantern or pole, got {style!r}")
    return _raw(m, [("metal", COLORS["metal"]), ("light", COLORS["light"])], f"lamp_{style}")


def bench_mesh() -> dict:
    """A 1.8 m bench: wooden seat and back on two metal frames; whoever sits on it looks along -y."""
    m = _Mesh()
    for x in (-0.75, 0.75):
        _prism(m, _rect(x, 0.0, 0.06, 0.45), 0.0, 0.42, 1)                 # legs and frame
        _prism(m, _rect(x, 0.2, 0.06, 0.06), 0.42, 0.85, 1)
    _prism(m, _rect(0, 0.0, 1.8, 0.46), 0.42, 0.47, 0)                     # seat
    _prism(m, _rect(0, 0.2, 1.8, 0.05), 0.52, 0.85, 0)                     # back
    return _raw(m, [("wood", COLORS["wood"]), ("metal", COLORS["metal"])], "bench")


def bollard_mesh() -> dict:
    m = _Mesh()
    _prism(m, _ring(0, 0, 0.11, 8, math.pi / 8), 0.0, 0.8, 0)
    _prism(m, _ring(0, 0, 0.13, 8, math.pi / 8), 0.8, 0.9, 0, _ring(0, 0, 0.05, 8, math.pi / 8))
    return _raw(m, [("metal", COLORS["metal"])], "bollard")


def fountain_mesh() -> dict:
    """An octagonal stone basin 8 m across with water in it, a column and an upper bowl."""
    m = _Mesh()
    out = _ring(0, 0, FOUNTAIN_R, 8, math.pi / 8)
    inn = _ring(0, 0, FOUNTAIN_R - 0.4, 8, math.pi / 8)
    for i in range(8):                                                     # the basin wall, piece by piece
        j = (i + 1) % 8
        m.box([out[i], out[j], inn[j], inn[i]], [0.0] * 4, [0.6] * 4, 0)
    _prism(m, inn, 0.0, 0.45, 1)                                           # the water
    _prism(m, _ring(0, 0, 0.55, 8, math.pi / 8), 0.45, 1.6, 0, _ring(0, 0, 0.4, 8, math.pi / 8))
    _prism(m, _ring(0, 0, 0.5, 8, math.pi / 8), 1.6, 1.95, 0, _ring(0, 0, 1.4, 8, math.pi / 8))
    _prism(m, _ring(0, 0, 1.25, 8, math.pi / 8), 1.95, 2.0, 1)
    _prism(m, _ring(0, 0, 0.2, 8, math.pi / 8), 2.0, 2.9, 0, _ring(0, 0, 0.12, 8, math.pi / 8))
    _prism(m, _ring(0, 0, 0.3, 8, math.pi / 8), 2.9, 3.2, 0, _ring(0, 0, 0.05, 8, math.pi / 8))
    return _raw(m, [("stone", COLORS["stone"]), ("water", COLORS["water"])], "fountain")


def monument_mesh() -> dict:
    """Three steps, a pedestal and an obelisk with its pyramid cap, 11 m high."""
    m = _Mesh()
    z = 0.0
    for w in (5.0, 4.0, 3.0):
        _prism(m, _rect(0, 0, w, w), z, z + 0.35, 0)
        z += 0.35
    _prism(m, _rect(0, 0, 1.8, 1.8), z, z + 2.0, 1)
    z += 2.0
    _prism(m, _rect(0, 0, 2.0, 2.0), z, z + 0.25, 1)
    z += 0.25
    _prism(m, _rect(0, 0, 1.0, 1.0), z, 10.2, 1, _rect(0, 0, 0.6, 0.6))
    _prism(m, _rect(0, 0, 0.6, 0.6), 10.2, 11.0, 1, _rect(0, 0, 0.02, 0.02))
    return _raw(m, [("stone", COLORS["plinth"]), ("plinth", COLORS["stone"])], "monument")


def stall_mesh(variant: int) -> dict:
    """A market stall: counter, four posts and a pitched canvas roof; the counter faces -y."""
    w, d = STALL
    m = _Mesh()
    _prism(m, _rect(0, -d / 2 + 0.3, w - 0.2, 0.6), 0.0, 0.9, 0)          # counter at the front
    for x in (-w / 2 + 0.05, w / 2 - 0.05):
        for y in (-d / 2 + 0.05, d / 2 - 0.05):
            _prism(m, _rect(x, y, 0.07, 0.07), 0.0, 2.2, 0)
    # the roof: a thin ridge prism over the stall, its triangular gable ends at +-x
    for s in (-1, 1):
        y0, y1 = s * (d / 2 + 0.15), 0.0
        z0, z1 = 2.2, 2.65
        a, b, c, e = (-w / 2 - 0.1, y0, z0), (w / 2 + 0.1, y0, z0), (w / 2 + 0.1, y1, z1), (-w / 2 - 0.1, y1, z1)
        m.face([a, b, c, e], 1, (0, s * 0.5, 1))                           # top of the slope
        m.face([(x, y, z - 0.04) for x, y, z in (a, b, c, e)], 1, (0, -s * 0.2, -1))   # its underside
        m.face([a, b, (b[0], b[1], z0 - 0.04), (a[0], a[1], z0 - 0.04)], 1, (0, s, 0))  # the eave
    for x in (-w / 2 - 0.1, w / 2 + 0.1):                                  # gable ends
        sx = 1 if x > 0 else -1
        m.face([(x, -(d / 2 + 0.15), 2.2), (x, d / 2 + 0.15, 2.2), (x, 0.0, 2.65)], 1, (sx, 0, 0))
    return _raw(m, [("wood", COLORS["wood"]), ("canvas", COLORS["canvas"][variant % 3])], f"stall_{variant}")


def furniture_meshes() -> dict[str, dict]:
    """Every shared furniture mesh, by instance key."""
    out = {"lamp_lantern": lamp_mesh("lantern"), "lamp_pole": lamp_mesh("pole"), "bench": bench_mesh(),
           "bollard": bollard_mesh(), "fountain": fountain_mesh(), "monument": monument_mesh()}
    for k in range(3):
        out[f"stall_{k}"] = stall_mesh(k)
    return out


def facing(d: Point) -> float:
    """rotation_deg that turns a furniture mesh's front (local -y) towards direction d."""
    return round(math.degrees(math.atan2(-d[1], -d[0])) - 90.0, 1)


def place(key: str, p: Point, rot: float = 0.0) -> tuple[str, dict]:
    return key, {"x": round(p[0], 2), "y": round(p[1], 2), "rotation_deg": round(rot, 1), "scale": 1.0}


# ------------------------------------------------------------------ placing

def street_lamps(graph, width_of, in_sidewalk, blocked, lantern_at, level: str, centre_r, rng: random.Random,
                 tree_gap: float = 9.0, tree_spacing: float = 12.0) -> list[tuple[str, dict]]:
    """Lamps on the kerb line, half-way between the street trees (whose positions _street_trees fixes
    from the same street edges). some: main roads and streets in the old town, on both sides; full:
    every street, local streets on one side only, alternating. in_sidewalk(p) says whether p is on a
    block's sidewalk, blocked(p) whether something (river, bridge) is in the way, lantern_at(p) whether
    the old-town lantern style belongs there and centre_r(p) whether p is in the old town."""
    out = []
    for (a, b), kind in sorted(graph.kind.items()):
        p, q = graph.nodes[a], graph.nodes[b]
        mid = mul(add(p, q), 0.5)
        if level == "some" and kind != "main" and not centre_r(mid):
            continue
        L = dist(p, q)
        if L < 2 * tree_gap + 4:
            continue
        u = unit(heading(p, q))
        n = (-u[1], u[0])
        off = width_of(kind) / 2 + LAMP_KERB
        count = int((L - 2 * tree_gap) // tree_spacing) + 1
        start = tree_gap + (L - 2 * tree_gap - (count - 1) * tree_spacing) / 2
        sides = (1, -1) if kind == "main" or level == "some" else ((1,) if (a + b) % 2 else (-1,))
        step = max(1, round(LAMP_SPACING / tree_spacing))
        for side in sides:
            first = 0 if side == 1 else step // 2             # staggered across the street
            for k in range(first, count - 1, step):
                t = start + (k + 0.5) * tree_spacing
                x = (p[0] + u[0] * t + n[0] * off * side, p[1] + u[1] * t + n[1] * off * side)
                if not in_sidewalk(x) or blocked(x):
                    continue
                style = "lamp_lantern" if lantern_at(x) else "lamp_pole"
                out.append(place(style, x, facing(mul(n, -side))))     # the pole's arm out over the street
    return out


def _edges(poly: Polygon):
    n = len(poly)
    for i in range(n):
        yield poly[i], poly[(i + 1) % n]


def _inward(poly: Polygon, a: Point, b: Point) -> Point:
    u = unit(heading(a, b))
    n = (-u[1], u[0])
    return n if signed_area(poly) > 0 else (-n[0], -n[1])


def edge_benches(poly: Polygon, spacing: float, inset: float, trees: list[Point], min_edge: float = 12.0) -> list:
    """Benches along the inside of a polygon's edges, facing in, clear of trees."""
    out = []
    for a, b in _edges(poly):
        L = dist(a, b)
        if L < min_edge:
            continue
        u = unit(heading(a, b))
        n = _inward(poly, a, b)
        k = max(1, int(L // spacing))
        for i in range(k):
            t = L * (i + 0.5) / k
            p = add(add(a, mul(u, t)), mul(n, inset))
            if not point_in_polygon(p[0], p[1], poly) or _near(p, trees, CLEAR_OF_TREES + 0.9):
                continue
            if min(point_segment_distance(p, c, d) for c, d in _edges(poly)) < inset - 0.3:
                continue                                       # a corner too sharp for it
            out.append(place("bench", p, facing(n)))
    return out


def _near(p: Point, pts: list[Point], r: float) -> bool:
    return any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < r * r for q in pts)


def pole_of(poly: Polygon, step: float = 2.0) -> tuple[Point, float]:
    """The point inside a polygon furthest from its edges (on a grid), and that distance."""
    xs, ys = zip(*poly)
    best, br = None, -1.0
    y = min(ys) + step / 2
    while y < max(ys):
        x = min(xs) + step / 2
        while x < max(xs):
            if point_in_polygon(x, y, poly):
                r = min(point_segment_distance((x, y), a, b) for a, b in _edges(poly))
                if r > br:
                    best, br = (x, y), r
            x += step
        y += step
    if best is None:
        c = (sum(xs) / len(xs), sum(ys) / len(ys))
        return c, 0.0
    return best, br


def square_layout(land: Polygon, kind: str, tree_keys: list[str], rng: random.Random) -> dict:
    """What stands on the main square: the centrepiece at the point furthest from the edges, benches in a
    ring facing it, trees round the edge, lamps at the corners and (market) rows of stalls.
    Returns {"items": [(key, placement)], "trees": [...], "centre": point, "clear": radius}."""
    c, r = pole_of(land)
    items, trees = [], []
    ring = 0.0
    if kind == "fountain":
        items.append(place("fountain", c, rng.uniform(0, 45)))
        ring = FOUNTAIN_R + 2.5
    elif kind == "monument":
        items.append(place("monument", c, rng.uniform(0, 90)))
        ring = 5.5
    elif kind == "market":
        items += _stalls(land, c, r, rng)
    if ring and r > ring + 2.0:
        for i in range(6):
            a = math.pi / 6 + 2 * math.pi * i / 6
            p = add(c, mul(unit(a), ring))
            items.append(place("bench", p, facing(mul(unit(a), -1))))
    # trees every 10 m round the edge, 3 m in, clear of the middle
    for a, b in _edges(land):
        L = dist(a, b)
        if L < 8.0:
            continue
        u = unit(heading(a, b))
        n = _inward(land, a, b)
        k = max(1, int(L // 10.0))
        for i in range(k):
            p = add(add(a, mul(u, L * (i + 0.5) / k)), mul(n, 3.0))
            if (point_in_polygon(p[0], p[1], land) and dist(p, c) > max(ring, 6.0) + 3.0
                    and min(point_segment_distance(p, e, f) for e, f in _edges(land)) > 2.0
                    and not _near(p, trees, 6.0)):
                trees.append(p)
    tree_items = [(rng.choice(tree_keys), {"x": round(p[0], 2), "y": round(p[1], 2),
                   "rotation_deg": round(rng.uniform(-180, 180), 1), "scale": round(rng.uniform(0.55, 0.7), 3)})
                  for p in trees] if tree_keys else []
    for v in land:                                             # a lamp in each corner
        inward = [add(v, mul(_inward(land, a, b), 1.5)) for a, b in _edges(land) if v in (a, b)]
        p = mul(add(inward[0], inward[1]), 0.5) if len(inward) == 2 else v
        p = add(p, mul(unit(heading(v, c)), 1.0))
        if point_in_polygon(p[0], p[1], land) and not _near(p, trees, CLEAR_OF_TREES):
            items.append(place("lamp_lantern", p))
    return {"items": items, "trees": tree_items, "centre": c, "clear": r}


def _stalls(land: Polygon, c: Point, r: float, rng: random.Random) -> list:
    """Two to four rows of stalls back to back around the square's middle, aligned with its longest edge."""
    a, b = max(_edges(land), key=lambda e: dist(*e))
    ang = heading(a, b)
    u, n = unit(ang), unit(ang + math.pi / 2)
    w, d = STALL
    out = []
    # four rows: two back to back in the middle, one facing each across a 4 m aisle; counters face the aisles
    for off, front in ((-(1.5 * d + 4.0), 1), (-0.5 * d, -1), (0.5 * d, 1), (1.5 * d + 4.0, -1)):
        for k in range(-3, 4):
            p = add(add(c, mul(u, k * (w + 0.4))), mul(n, off))
            corners = [add(add(p, mul(u, sx * w / 2)), mul(n, sy * d / 2)) for sx in (-1, 1) for sy in (-1, 1)]
            if not all(point_in_polygon(q[0], q[1], land) and
                       min(point_segment_distance(q, e, f) for e, f in _edges(land)) > 2.5 for q in corners):
                continue
            out.append(place(f"stall_{rng.randrange(3)}", p, facing(mul(n, front))))
    return out


# ------------------------------------------------------------------ boundaries (one world mesh)

class Boundaries:
    """Fences, walls, hedges and railings in world coordinates, as one raw mesh."""
    ROLES = (("stone", COLORS["stone"]), ("leaf", COLORS["leaf"]), ("fence", COLORS["fence"]),
             ("railing", COLORS["railing"]))

    def __init__(self):
        self.m = _Mesh()
        self.length = {"wall": 0.0, "hedge": 0.0, "fence": 0.0, "railing": 0.0}

    def run(self, kind: str, a: Point, b: Point, za: float, zb: float | None = None) -> None:
        """One straight run of boundary from a to b, its foot at height za at a and zb (default za) at b."""
        L = dist(a, b)
        if L < 0.5:
            return
        zb = za if zb is None else zb
        u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        n = (-u[1], u[0])
        self.length[kind] += L

        def slab(p, q, t, z0p, z0q, h0, h1, mat):
            h = mul(n, t / 2)
            self.m.box([add(p, mul(h, -1)), add(q, mul(h, -1)), add(q, h), add(p, h)],
                       [z0p + h0, z0q + h0, z0q + h0, z0p + h0], [z0p + h1, z0q + h1, z0q + h1, z0p + h1], mat)

        if kind == "wall":
            slab(a, b, WALL[1], za, zb, 0.0, WALL[0], 0)
        elif kind == "hedge":
            slab(a, b, HEDGE[1], za, zb, 0.0, HEDGE[0], 1)
        else:
            h, every = FENCE if kind == "fence" else RAILING
            mat, t = (2, 0.09) if kind == "fence" else (3, 0.05)
            k = max(1, int(math.ceil(L / every)))
            for i in range(k + 1):
                s = min(L, i * L / k)
                c = add(a, mul(u, s))
                zc = za + (zb - za) * s / L
                e = mul(u, t / 2)
                slab(add(c, mul(e, -1)), add(c, e), t, zc, zc, 0.0, h, mat)
            rails = (0.3, h - 0.15) if kind == "fence" else (0.12, h - 0.08)
            for zr in rails:
                slab(a, b, t * 0.5, za, zb, zr, zr + 0.07, mat)

    def mesh(self) -> dict | None:
        if not self.m.faces:
            return None
        out = _raw(self.m, list(self.ROLES), "boundaries")
        out["source"] = {"generator": "urban", "kind": "boundaries"}
        return out


def front_runs(front: tuple[Point, Point], inward: Point, door: Point | None, inset: float = FRONT_INSET,
               gap: float = GATE, trim: float = 0.6) -> list[tuple[Point, Point]]:
    """The frontage of a lot moved `inset` into it, trimmed at both ends, with a gap opposite the door."""
    a, b = front
    L = dist(a, b)
    if L < 2 * trim + gap + 1.0:
        return []
    u = unit(heading(a, b))
    off = mul(inward, inset)
    s0, s1 = trim, L - trim
    if door is None:
        cuts = [(s0, s1)]
    else:
        sd = (door[0] - a[0]) * u[0] + (door[1] - a[1]) * u[1]
        sd = min(max(sd, s0 + gap / 2), s1 - gap / 2)
        cuts = [(s0, sd - gap / 2), (sd + gap / 2, s1)]
    return [(add(add(a, mul(u, x0)), off), add(add(a, mul(u, x1)), off)) for x0, x1 in cuts if x1 - x0 > 0.5]


def ring_runs(poly: Polygon, inset: float, gate_every: float = 60.0) -> list[tuple[Point, Point]]:
    """A polygon's edges moved `inset` inside, with a gate in the middle of every edge (two on long ones)."""
    out = []
    for a, b in _edges(poly):
        L = dist(a, b)
        if L < 4.0:
            continue
        u = unit(heading(a, b))
        off = mul(_inward(poly, a, b), inset)
        gates = max(1, int(L // gate_every) + (1 if L >= gate_every / 2 else 0)) if L > 10 else 0
        s = 1.0
        for g in range(gates):
            sg = L * (g + 1) / (gates + 1)
            if sg - GATE - s > 0.5:
                out.append((add(add(a, mul(u, s)), off), add(add(a, mul(u, sg - GATE)), off)))
            s = sg + GATE
        if L - 1.0 - s > 0.5:
            out.append((add(add(a, mul(u, s)), off), add(add(a, mul(u, L - 1.0)), off)))
    return out


def hedge_pieces(a: Point, b: Point) -> list[tuple[str, dict]]:
    """A run of hedge from a to b as instances of the flora hedge meshes (urban.meshes.hedge_meshes): the run
    split into equal pieces of at most 4 m, each the nearest stock length (pieces overlap or part by at most
    12 cm)."""
    from .meshes import HEDGE_LENGTHS

    L = dist(a, b)
    if L < HEDGE_LENGTHS[0]:
        return []
    n = max(1, math.ceil(L / HEDGE_LENGTHS[-1]))
    piece = L / n
    stock = min(HEDGE_LENGTHS, key=lambda x: (abs(x - piece), x))
    rot = math.degrees(heading(a, b))
    u = unit(heading(a, b))
    return [(f"hedge_{stock:.2f}", {"x": round(a[0] + u[0] * piece * (i + 0.5), 2),
                                    "y": round(a[1] + u[1] * piece * (i + 0.5), 2),
                                    "rotation_deg": round(rot, 1), "scale": 1.0}) for i in range(n)]


def boundary_kind(choice: str, regularity: float, rng: random.Random) -> str:
    """The boundary of one house lot. auto: low stone walls in the old, organic districts; hedges and
    picket fences in suburbs and planned grids."""
    if choice == "walls":
        return "wall"
    if choice == "hedges":
        return "hedge"
    if choice == "fences":
        return "fence"
    if regularity < 0.25:
        return "wall" if rng.random() < 0.8 else "hedge"
    return "hedge" if rng.random() < 0.55 else "fence"
