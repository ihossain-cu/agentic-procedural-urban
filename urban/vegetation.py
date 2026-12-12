"""Plants in urban scenes: street-tree rows, park and courtyard scatter, and the plant mesh catalogue.

Placement is plain Python and needs no generator: every function returns (key, placement) pairs, where
the key names a mesh (urban.meshes.plant_meshes makes "oak_0", "oak_1", ...). Plants and buildings go
into one scene, and identical plants share one mesh.
"""

from __future__ import annotations

import math
import random

Rect = tuple[float, float, float, float]          # x0, x1, y0, y1 (axis-aligned footprint)
Polygon = list[tuple[float, float]]


# ---------------------------------------------------------------- species keys

def keys_by_species(meshes: dict[str, dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key in meshes:
        out.setdefault(key.rsplit("_", 1)[0], []).append(key)
    return out


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    total = sum(weights.values())
    r = rng.uniform(0, total)
    for name, w in weights.items():
        r -= w
        if r <= 0:
            return name
    return name


# ---------------------------------------------------------------- habitat (terrain only)

# How each species answers to its site: (wet, steep). wet > 0 favours moist ground (valley floors, river
# banks), < 0 dry ground; steep > 0 favours slopes. Willows and poplars line rivers, pines and scrub take
# dry, steep ground, oaks and maples the moderate ground between.
HABITAT = {"willow": (2.5, -1.5), "poplar": (1.5, -0.8), "maple": (0.4, -0.3), "oak": (-0.3, 0.0),
           "birch": (0.0, 0.6), "pine": (-1.8, 1.6), "shrub": (-0.5, 1.0), "palm": (-0.5, -0.5),
           # flora 0.7: olives and cypresses on dry slopes, spruce on cool steep ground, bamboo and pampas by water
           "apple": (0.2, -0.4), "cherry": (0.1, -0.3), "olive": (-1.6, 1.0), "cypress": (-1.2, 0.8),
           "spruce": (0.3, 1.3), "lilac": (0.0, 0.0), "hydrangea": (1.0, -0.5), "groundcover": (-0.3, 1.2),
           "grass": (0.5, 0.3), "pampas": (1.2, -0.5), "bamboo": (1.8, -1.0)}

# Planting palettes (CitySpec.planting.palette): the species of street trees, parks, gardens, river banks and
# woods. temperate is the mix towns have always had; the others replace only the mixes they name.
PALETTES = {
    "temperate": {},
    "flowering": {"street_species": ("cherry", "maple", "birch", "oak"),
                  "park_mix": {"oak": 3, "maple": 2, "cherry": 2, "birch": 2, "willow": 1},
                  "garden_mix": {"lilac": 2, "hydrangea": 2, "shrub": 1, "cherry": 1, "apple": 1},
                  "park_shrubs": {"hydrangea": 1, "lilac": 1, "shrub": 1}},
    "orchard": {"park_mix": {"apple": 3, "cherry": 2, "oak": 2, "maple": 1},
                "garden_mix": {"apple": 2, "cherry": 1, "shrub": 2, "lilac": 1},
                "wood_mix": {"oak": 3, "apple": 2, "cherry": 1, "birch": 2, "maple": 2}},
    "mediterranean": {"street_species": ("olive", "cypress", "palm"), "main_species": "cypress",
                      "park_mix": {"olive": 3, "cypress": 2, "pine": 2, "palm": 1},
                      "bank_mix": {"poplar": 2, "willow": 1, "pampas": 1},
                      "garden_mix": {"olive": 1, "cypress": 1, "shrub": 2, "groundcover": 1},
                      "park_shrubs": {"shrub": 1, "groundcover": 1},
                      "wood_mix": {"pine": 3, "olive": 2, "cypress": 2, "oak": 1}},
    "alpine": {"street_species": ("maple", "birch", "oak"), "main_species": "maple",
               "park_mix": {"spruce": 3, "pine": 2, "birch": 2, "maple": 2},
               "bank_mix": {"willow": 2, "birch": 2, "poplar": 1},
               "garden_mix": {"shrub": 3, "birch": 1, "spruce": 1, "apple": 1},
               "wood_mix": {"spruce": 4, "pine": 2, "birch": 2}},
}
MAX_PLANT_SLOPE = 35.0     # degrees: steeper ground is left bare


def habitat_weights(base: dict[str, float], moisture: float, slope_deg: float) -> dict[str, float]:
    """Species weights for one site: the base mix scaled by how well each species suits its moisture (0 dry
    to 1 wet) and slope. The species stay those of the base mix; only their shares change."""
    out = {}
    for sp, w in base.items():
        wet, steep = HABITAT.get(sp, (0.0, 0.0))
        out[sp] = w * math.exp(wet * (moisture - 0.35) * 2.5 + steep * min(slope_deg, 30.0) / 15.0)
    return out


# ---------------------------------------------------------------- geometry helpers

def point_in_polygon(x: float, y: float, poly: Polygon) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def in_rect(x: float, y: float, r: Rect, margin: float = 0.0) -> bool:
    return r[0] - margin <= x <= r[1] + margin and r[2] - margin <= y <= r[3] + margin


def rect_poly(r: Rect) -> Polygon:
    return [(r[0], r[2]), (r[1], r[2]), (r[1], r[3]), (r[0], r[3])]


def poisson_disk(poly: Polygon, min_dist: float, rng: random.Random, k: int = 30,
                 avoid: list[Rect] = (), margin: float = 0.0, max_points: int = 100_000) -> list[tuple[float, float]]:
    """Bridson's Poisson-disk sampling inside a polygon: no two points closer than min_dist, and no point
    inside an avoided rectangle (grown by margin). Natural-looking, evenly spread planting."""
    xs, ys = zip(*poly)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cell = min_dist / math.sqrt(2)
    grid: dict[tuple[int, int], tuple[float, float]] = {}

    def ok(p):
        if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1) or not point_in_polygon(p[0], p[1], poly):
            return False
        if any(in_rect(p[0], p[1], r, margin) for r in avoid):
            return False
        gx, gy = int((p[0] - x0) / cell), int((p[1] - y0) / cell)
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                q = grid.get((i, j))
                if q and (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < min_dist ** 2:
                    return False
        return True

    def add(p):
        grid[(int((p[0] - x0) / cell), int((p[1] - y0) / cell))] = p
        points.append(p)
        active.append(p)

    points: list[tuple[float, float]] = []
    active: list[tuple[float, float]] = []
    for _ in range(200):  # a first point that satisfies the constraints
        p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        if ok(p):
            add(p)
            break
    while active and len(points) < max_points:
        i = rng.randrange(len(active))
        base = active[i]
        for _ in range(k):
            a, d = rng.uniform(0, 2 * math.pi), rng.uniform(min_dist, 2 * min_dist)
            p = (base[0] + d * math.cos(a), base[1] + d * math.sin(a))
            if ok(p):
                add(p)
                break
        else:
            active.pop(i)
    return points


# ---------------------------------------------------------------- placement

def _placement(rng, x, y, scale):
    return {"x": round(x, 2), "y": round(y, 2), "rotation_deg": round(rng.uniform(-180, 180), 1),
            "scale": round(scale, 3)}


def scatter(poly: Polygon, species: dict[str, float], keys: dict[str, list[str]], rng: random.Random,
            min_dist: float, avoid: list[Rect] = (), margin: float = 1.0, scale=(0.85, 1.1),
            max_points: int = 100_000, site=None) -> list[tuple[str, dict]]:
    """Plants spread through a polygon (a park, a courtyard), species drawn by weight. site(x, y), when
    given, returns the weights for that spot (see habitat_weights)."""
    out = []
    for x, y in poisson_disk(poly, min_dist, rng, avoid=avoid, margin=margin, max_points=max_points):
        sp = pick(rng, species if site is None else site(x, y, species))
        out.append((rng.choice(keys[sp]), _placement(rng, x, y, rng.uniform(*scale))))
    return out


def street_trees(a: tuple[float, float], b: tuple[float, float], offset: float, spacing: float, keys: list[str],
                 rng: random.Random, sides=(1, -1), end_gap: float = 0.0, jitter: float = 0.4,
                 scale=(0.8, 0.95), avoid: list[Rect] = (), margin: float = 0.0) -> list[tuple[str, dict]]:
    """A row of trees each side of the street centreline a->b, `offset` metres from it, every `spacing`
    metres, leaving `end_gap` clear at both ends (junctions). One species per street, as in most cities:
    pass that species' variety keys."""
    (ax, ay), (bx, by) = a, b
    length = math.hypot(bx - ax, by - ay)
    if length <= 2 * end_gap:
        return []
    ux, uy = (bx - ax) / length, (by - ay) / length
    nx, ny = -uy, ux
    usable = length - 2 * end_gap
    n = int(usable // spacing) + 1
    start = end_gap + (usable - (n - 1) * spacing) / 2      # centre the row between the junctions
    out = []
    for side in sides:
        for k in range(n):
            t = start + k * spacing + rng.uniform(-jitter, jitter)
            x = ax + ux * t + nx * offset * side
            y = ay + uy * t + ny * offset * side
            if any(in_rect(x, y, r, margin) for r in avoid):
                continue
            out.append((rng.choice(keys), _placement(rng, x, y, rng.uniform(*scale))))
    return out
