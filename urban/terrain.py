"""Terrain: a heightfield under the town, and the town fitted onto it.

The ground is a regular grid of heights (`Heightfield`), made in numpy from value-noise fBm, a broad
shape chosen by the terrain kind, light thermal erosion and a valley carved along the river. The town is
then laid on it in planar pieces, the way towns on slopes are built:

    streets     each street is a straight grade between its two junctions; junction heights are a
                least-squares fit that stays close to the ground and keeps grades low
    sidewalks   strips along each block edge, a kerb above the street beside them
    lots        flat terraces at the height of the street in front of them (a whole block shares one
                terrace when its street heights differ by less than BLOCK_FLAT)
    parks       a tilted plane fitted to the streets around them
    walls       retaining walls wherever two neighbouring terraces, or a terrace and a sidewalk, differ
                by more than WALL_MIN
    ground      the grid is cut and filled to sit just under every town surface, and blends back to the
                natural ground outside the town; the river channel keeps its carved bed

Everything here is plain Python and numpy (scipy for distance fields and the sparse solve, Pillow to
rasterise polygons). The same settings and seed give the same terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geom2d import Point, Polygon, dist, point_in_polygon, signed_area

RELIEF = {"gentle": 8.0, "moderate": 20.0, "steep": 45.0}    # height range across the town (m)
KINDS = ("rolling", "hill_town", "valley", "coastal")
COLORS = {"country": "#9fb57f", "bank": "#8fae6a", "wall": "#9a9184", "water": "#6f9fc4", "sand": "#d8c99a"}

WALL_MIN = 0.3          # smallest height step that gets a retaining wall (m)
BLOCK_FLAT = 1.2        # a block whose lot terraces differ by less than this becomes one terrace (m)
SURFACE_SIGMA = 6.0      # street surface: how far (m) a street's grade reaches into its neighbours at a junction
SINK = 0.15             # the ground sits this far under the town surfaces (m)
BLEND = 15.0            # distance over which cut and fill blend back to natural ground (m)
FLOODPLAIN = 1.2        # river banks stand this far above the water (m)
CHANNEL = 1.5           # depth of the river channel under the water surface (m)
SEA = 0.0               # sea level (m)
SHORE = 1.0             # streets keep to land at least this high above the sea (m)
COUNTRY_PAD = 300.0     # the ground extends this far beyond the town edge (m)


def country_extent(boundary) -> tuple[float, float, float, float]:
    xs, ys = zip(*boundary)
    return (min(xs) - COUNTRY_PAD, max(xs) + COUNTRY_PAD, min(ys) - COUNTRY_PAD, max(ys) + COUNTRY_PAD)


@dataclass
class TerrainSettings:
    """Numbers behind CitySpec.terrain. kind: rolling, hill_town, valley or coastal; relief: height range
    across the town before the river valley is carved (m); high_ground: bearing (radians) of a hill town's
    top from the centre, or None for a hill on the old centre; coast: bearing (radians) of the sea from the
    centre (coastal only). Streets steer to keep under max_main_grade (main roads) and max_grade (side
    streets) and are refused above hard_grade; slope_aware False grows them as on flat ground."""
    kind: str = "rolling"
    relief: float = RELIEF["moderate"]
    high_ground: float | None = None
    coast: float | None = None
    woodland: float = 0.0             # share of the countryside under woods (0: none, as before)
    habitat: bool = True              # species chosen by moisture and slope; False: the plain mixes
    slope_aware: bool = True
    max_main_grade: float = 0.07
    max_grade: float = 0.10
    hard_grade: float = 0.16
    cell: float = 6.0
    octaves: int = 4
    erosion_passes: int = 40
    talus_deg: float = 33.0
    grade_weight: float = 250.0       # junction fit: larger keeps streets flatter, at the cost of more cut and fill


# ------------------------------------------------------------------ the heightfield

class Heightfield:
    """Heights on a regular grid: h[j, i] at (x0 + i * cell, y0 + j * cell)."""

    def __init__(self, x0: float, y0: float, cell: float, h: np.ndarray):
        self.x0, self.y0, self.cell, self.h = float(x0), float(y0), float(cell), np.asarray(h, dtype=float)

    @property
    def shape(self):
        return self.h.shape

    def grid(self):
        ny, nx = self.h.shape
        return np.meshgrid(self.x0 + np.arange(nx) * self.cell, self.y0 + np.arange(ny) * self.cell)

    def sample(self, x, y):
        """Bilinear height at points (scalars or arrays); clamped at the edges of the grid."""
        ny, nx = self.h.shape
        fx = np.clip((np.asarray(x, dtype=float) - self.x0) / self.cell, 0, nx - 1.000001)
        fy = np.clip((np.asarray(y, dtype=float) - self.y0) / self.cell, 0, ny - 1.000001)
        i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i, fy - j
        h = self.h
        return ((h[j, i] * (1 - tx) + h[j, i + 1] * tx) * (1 - ty) + (h[j + 1, i] * (1 - tx) + h[j + 1, i + 1] * tx) * ty)

    def __call__(self, x: float, y: float) -> float:
        return float(self.sample(x, y))

    def grade(self, p, q) -> float:
        """Rise over run between two points."""
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        return abs(self(*q) - self(*p)) / d if d > 1e-9 else 0.0

    def downhill(self, p) -> float:
        """Bearing (radians) of steepest descent at p."""
        e = self.cell
        gx = (self(p[0] + e, p[1]) - self(p[0] - e, p[1])) / (2 * e)
        gy = (self(p[0], p[1] + e) - self(p[0], p[1] - e)) / (2 * e)
        return math.atan2(-gy, -gx)

    def slope_deg(self) -> np.ndarray:
        gy, gx = np.gradient(self.h, self.cell)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def to_mesh(self, roles: np.ndarray | None = None, colors: dict | None = None) -> dict:
        """The grid as a raw mesh (quads, +z up). roles[j, i] picks the material of the quad whose lower
        left corner is (i, j): 0 country, 1 bank, 2 sand (listed only when used)."""
        colors = {**COLORS, **(colors or {})}
        ny, nx = self.h.shape
        X, Y = self.grid()
        verts = np.stack([X, Y, self.h], axis=-1).reshape(-1, 3).round(3)
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        faces = np.stack([a, b, c, d], axis=-1).reshape(-1, 4)
        fm = (np.zeros((ny - 1, nx - 1), dtype=int) if roles is None else roles[:-1, :-1].astype(int)).reshape(-1)
        x0, x1 = float(X.min()), float(X.max())
        y0, y1 = float(Y.min()), float(Y.max())
        return {
            "verts": verts.tolist(), "faces": faces.tolist(), "face_materials": fm.tolist(),
            "materials": [{"role": "country", "color": colors["country"]}, {"role": "bank", "color": colors["bank"]}]
                         + ([{"role": "sand", "color": colors["sand"]}] if fm.size and fm.max() >= 2 else []),
            "bbox": [x0, x1, y0, y1, float(self.h.min()), float(self.h.max())],
            "radius": max(abs(x0), abs(x1), abs(y0), abs(y1)),
            "source": {"generator": "urban", "kind": "terrain"},
        }


def sea_mesh(extent) -> dict:
    """A flat sea surface over the whole extent at sea level; the land covers it where it is higher."""
    x0, x1, y0, y1 = extent
    return {"verts": [[x0, y0, SEA], [x1, y0, SEA], [x1, y1, SEA], [x0, y1, SEA]], "faces": [[0, 1, 2, 3]],
            "face_materials": [0], "materials": [{"role": "water", "color": COLORS["water"]}],
            "bbox": [x0, x1, y0, y1, SEA, SEA], "radius": max(abs(x0), abs(x1), abs(y0), abs(y1)),
            "source": {"generator": "urban", "kind": "sea"}}


def fbm(shape: tuple[int, int], cell: float, wavelength: float, octaves: int, rng: np.random.Generator,
        persistence: float = 0.5) -> np.ndarray:
    """Value-noise fractal Brownian motion: random lattices of halving spacing, cubic-interpolated onto the
    grid and summed with falling weights. Returned with zero mean and unit standard deviation."""
    from scipy.ndimage import map_coordinates

    ny, nx = shape
    out = np.zeros(shape)
    amp, lam = 1.0, wavelength
    jj, ii = np.mgrid[0:ny, 0:nx].astype(float)
    for _ in range(octaves):
        step = lam / cell                                     # grid cells per lattice cell
        lat = rng.standard_normal((int(ny / step) + 4, int(nx / step) + 4))
        out += amp * map_coordinates(lat, [jj / step + 1, ii / step + 1], order=3, mode="nearest")
        amp *= persistence
        lam /= 2
    return (out - out.mean()) / (out.std() or 1.0)


def thermal_erosion(h: np.ndarray, cell: float, passes: int, talus_deg: float = 33.0, rate: float = 0.25) -> np.ndarray:
    """Material slides from any cell steeper than the talus angle to its lower 4-neighbours."""
    h = h.copy()
    limit = math.tan(math.radians(talus_deg)) * cell
    for _ in range(passes):
        moved = np.zeros_like(h)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            nb = np.roll(h, shift, axis=axis)
            d = h - nb - limit
            if axis == 0:
                d[0 if shift == 1 else -1, :] = 0
            else:
                d[:, 0 if shift == 1 else -1] = 0
            flow = np.where(d > 0, rate * d / 2, 0.0)
            moved -= flow
            moved += np.roll(flow, -shift, axis=axis)
        h += moved
    return h


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class River:
    """The carved river: arc length along the centre line, water surface height at each point."""
    pts: np.ndarray            # (n, 2) dense centre line, upstream to downstream
    s: np.ndarray              # arc length (m)
    water: np.ndarray          # water surface height (m), never rising downstream
    half: float                # half the water width (m)

    def water_at(self, x, y):
        """Water height at the nearest centre-line point."""
        p = np.stack([np.atleast_1d(x), np.atleast_1d(y)], axis=-1)
        k = np.argmin(((p[:, None, :] - self.pts[None]) ** 2).sum(-1), axis=1)
        return self.water[k]


def _densify(line: list[Point], step: float) -> np.ndarray:
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        n = max(1, int(math.ceil(dist(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return np.array(out)


def natural_terrain(plan, ts: TerrainSettings, extent: tuple[float, float, float, float], seed: int):
    """The ground before the town: shape by kind, noise, erosion and the river valley.
    Returns (Heightfield, River or None, distance to the river centre line per cell or None)."""
    from scipy.ndimage import distance_transform_edt

    if ts.kind not in KINDS:
        raise ValueError(f"unknown terrain kind {ts.kind!r}; choose from {list(KINDS)}")
    x0, x1, y0, y1 = extent
    c = ts.cell
    nx, ny = int(math.ceil((x1 - x0) / c)) + 1, int(math.ceil((y1 - y0) / c)) + 1
    hf = Heightfield(x0, y0, c, np.zeros((ny, nx)))
    X, Y = hf.grid()
    R = plan.settings.radius
    rng = np.random.default_rng(10_007 + seed)
    noise = fbm((ny, nx), c, 0.7 * R, ts.octaves, rng)

    d_river = None
    dense = None
    if plan.river:
        dense = _densify(plan.river, c / 2)
        mask = np.ones((ny, nx), dtype=bool)
        ii = np.clip(np.round((dense[:, 0] - x0) / c).astype(int), 0, nx - 1)
        jj = np.clip(np.round((dense[:, 1] - y0) / c).astype(int), 0, ny - 1)
        mask[jj, ii] = False
        d_river, (nj, ni) = distance_transform_edt(mask, sampling=c, return_indices=True)

    cx, cy = plan.centre
    if ts.kind == "rolling":
        shape = noise
    elif ts.kind == "hill_town":
        top = (cx, cy) if ts.high_ground is None else (cx + 0.5 * R * math.cos(ts.high_ground),
                                                     cy + 0.5 * R * math.sin(ts.high_ground))
        shape = np.exp(-((X - top[0]) ** 2 + (Y - top[1]) ** 2) / (2 * (0.55 * R) ** 2)) + 0.12 * noise
    elif ts.kind == "valley":  # land rises from the river to ridges beyond the town edge
        if d_river is None:
            raise ValueError("a valley needs a river")
        shape = smoothstep(d_river / (0.9 * R)) + 0.12 * noise
    else:  # coastal: land rises inland from a shore about 0.45 R from the centre towards the sea
        if ts.coast is None:
            raise ValueError("a coastal town needs a coast bearing")
        along = (X - cx) * math.cos(ts.coast) + (Y - cy) * math.sin(ts.coast)
        land = (0.45 * R + 0.05 * R * noise - along) / R          # > 0 inland, < 0 at sea
        rise = np.clip(land, 0.0, 1.5) ** 0.8 + 0.08 * noise * smoothstep(land / 0.1)
        h = np.where(land > 0, ts.relief * rise / 1.1 + SHORE * 0.5, SEA - 6.0 * smoothstep(-land / 0.05) - 0.5)
        shape = None

    if shape is not None:
        inside = _rasterise([plan.boundary], hf) > 0
        lo, hi = np.percentile(shape[inside], [1, 99]) if inside.any() else (shape.min(), shape.max())
        h = (shape - lo) / max(hi - lo, 1e-9) * ts.relief
    h = thermal_erosion(h, c, ts.erosion_passes, ts.talus_deg)
    hf.h = h

    river = None
    if plan.river:
        # the water surface: the ground along the river, smoothed, never rising downstream
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
        g = hf.sample(dense[:, 0], dense[:, 1])
        k = max(1, int(60.0 / (c / 2)))
        g = np.convolve(np.pad(g, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
        if g[0] < g[-1]:                                       # it flows towards the lower end
            dense, g, s = dense[::-1], g[::-1], s[-1] - s[::-1]
        water = np.minimum.accumulate(g) - FLOODPLAIN - 0.5
        if ts.kind == "coastal":
            water = np.maximum(water, SEA)                     # it meets the sea at sea level
        half = plan.settings.river_width / 2
        river = River(dense, s, water, half)
        # carve: the channel, a flat floodplain beside it, then the valley side back to the natural ground
        # nearest centre-line point per cell, via the nearest marked cell (dense may have been reversed)
        lookup = np.full((ny, nx), -1)
        jj2 = np.clip(np.round((dense[:, 1] - y0) / c).astype(int), 0, ny - 1)
        ii2 = np.clip(np.round((dense[:, 0] - x0) / c).astype(int), 0, nx - 1)
        lookup[jj2, ii2] = np.arange(len(dense))
        w = water[lookup[nj, ni]]
        fp = w + FLOODPLAIN
        w0 = half + 10.0
        width = max(40.0, 1.5 * ts.relief)
        t = smoothstep((d_river - w0) / width)
        carved = fp + (h - fp) * t
        bank = np.clip((d_river - (half - 4.0)) / 12.0, 0.0, 1.0)     # the channel's sides: under the water
        carved = np.where(d_river < half + 8.0, (w - CHANNEL) + (fp - (w - CHANNEL)) * bank, carved)  # to its edge
        if ts.kind == "coastal":
            carved = np.where(h < SEA, np.minimum(h, carved), carved)   # no floodplain out at sea
        hf.h = carved
    return hf, river, d_river


def moisture(hf: Heightfield, d_water: np.ndarray | None) -> np.ndarray:
    """0 (dry) to 1 (wet): nearness to water plus D8 flow accumulation (where rain gathers)."""
    h = hf.h
    ny, nx = h.shape
    acc = np.ones(h.size)
    order = np.argsort(-h, axis=None)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    pad = np.pad(h, 1, mode="edge")
    best = np.zeros((ny, nx), dtype=int) - 1
    drop = np.zeros((ny, nx))
    for k, (dj, di) in enumerate(offs):
        nb = pad[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
        d = (h - nb) / math.hypot(dj, di)
        better = d > drop
        drop = np.where(better, d, drop)
        best = np.where(better, k, best)
    target = np.full(h.size, -1)
    jj, ii = np.divmod(np.arange(h.size), nx)
    has = best.reshape(-1) >= 0
    dj = np.array([o[0] for o in offs])[best.reshape(-1)[has]]
    di = np.array([o[1] for o in offs])[best.reshape(-1)[has]]
    target[has] = (jj[has] + dj) * nx + ii[has] + di
    tl = target.tolist()
    al = acc.tolist()
    for k in order.tolist():
        t = tl[k]
        if t >= 0:
            al[t] += al[k]
    acc = np.log1p(np.array(al)).reshape(ny, nx)
    wet = acc / (acc.max() or 1.0)
    near = np.exp(-d_water / 60.0) if d_water is not None else 0.0
    return np.clip(0.6 * near + 0.6 * wet, 0.0, 1.0)


# ------------------------------------------------------------------ rasterising polygons

def _rasterise(polys: list, hf: Heightfield, labels: list[int] | None = None) -> np.ndarray:
    """Label image on the grid: each polygon filled with its label (default 1), later ones on top.
    A cell belongs to a polygon when its centre is inside it."""
    from PIL import Image, ImageDraw

    ny, nx = hf.shape
    img = Image.new("I", (nx, ny), 0)
    d = ImageDraw.Draw(img)
    for k, poly in enumerate(polys):
        pts = [((p[0] - hf.x0) / hf.cell + 0.5, (p[1] - hf.y0) / hf.cell + 0.5) for p in poly]
        d.polygon(pts, fill=1 if labels is None else labels[k])
    return np.asarray(img, dtype=np.int64)


def plane_fit(pts3) -> tuple[float, float, float]:
    """Least-squares plane z = a x + b y + c through 3-D points."""
    P = np.asarray(pts3, dtype=float)
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    sol, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def plane_fits(surfaces) -> list[tuple[float, float, float]]:
    """plane_fit for many polygons at once (the same planes, to rounding): polygons with the same number
    of points are solved together."""
    out: list = [None] * len(surfaces)
    by_n: dict = {}
    for k, s in enumerate(surfaces):
        by_n.setdefault(len(s), []).append(k)
    for n, idx in by_n.items():
        if n < 3:
            for k in idx:
                out[k] = (0.0, 0.0, float(surfaces[k][0][2]))
            continue
        P = np.array([[p[:3] for p in surfaces[k]] for k in idx], dtype=float)       # (m, n, 3)
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        cx, cy, cz = x.mean(1, keepdims=True), y.mean(1, keepdims=True), z.mean(1, keepdims=True)
        X, Y, Zc = x - cx, y - cy, z - cz                                              # centred: well conditioned
        sxx, sxy, syy = (X * X).sum(1), (X * Y).sum(1), (Y * Y).sum(1)
        sxz, syz = (X * Zc).sum(1), (Y * Zc).sum(1)
        det = sxx * syy - sxy * sxy
        ok = np.abs(det) > 1e-9 * np.maximum(sxx * syy, 1e-12)
        safe = np.where(ok, det, 1.0)
        a = np.where(ok, (sxz * syy - syz * sxy) / safe, 0.0)
        b = np.where(ok, (syz * sxx - sxz * sxy) / safe, 0.0)
        c = cz[:, 0] - a * cx[:, 0] - b * cy[:, 0]
        for j, k in enumerate(idx):
            out[k] = (float(a[j]), float(b[j]), float(c[j])) if ok[j] else plane_fit(surfaces[k])
    return out


# ------------------------------------------------------------------ the town on the terrain

@dataclass
class TownGround:
    """The town fitted onto the terrain: junction heights, street grades, terraces and walls."""
    hf: Heightfield                       # natural ground (with the river valley)
    river: River | None
    d_river: np.ndarray | None
    graph: object
    node_z: dict = field(default_factory=dict)
    surfaces: list = field(default_factory=list)       # (polygon 3-D points) of every town surface, base heights
    terraces: list = field(default_factory=list)       # (block id, polygon, base z, ...) for walls
    walls: list = field(default_factory=list)          # quads of 4 [x, y, z]
    exclude: list = field(default_factory=list)        # polygons where the ground keeps its carved shape
    floors: dict = field(default_factory=dict)         # junction -> lowest height it may take (a harbour street)
    _seg: tuple | None = field(default=None, repr=False)   # street centre lines as arrays, for surface_z
    cuts: list = field(default_factory=list)           # (polygon, floor): ground kept at or below the natural
                                                       # ground and floor there, even beside a town surface

    # --- streets
    def grade_streets(self, weight: float) -> None:
        """Junction heights: close to the ground, with low grades along the streets (sparse least squares)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve

        g = self.graph
        nodes = sorted(g.adj)
        index = {n: k for k, n in enumerate(nodes)}
        pts = np.array([g.nodes[n] for n in nodes])
        t = self.hf.sample(pts[:, 0], pts[:, 1])
        ground = t.copy()
        if self.river is not None:                        # bridge ends stand on the bank, not in the channel
            w = self.river.water_at(pts[:, 0], pts[:, 1]) + FLOODPLAIN
            t = np.maximum(t, w)
        rows, cols, vals = [], [], []
        diag = np.ones(len(nodes))
        if self.floors:                                   # held firmly at or above their floor, on their own
            near = None                                   # ground (the bank rule above only near the river)
            if self.d_river is not None:
                d = Heightfield(self.hf.x0, self.hf.y0, self.hf.cell, self.d_river)
                near = d.sample(pts[:, 0], pts[:, 1]) < self.river.half + 30.0
            for n, f in self.floors.items():
                if n in index:
                    k = index[n]
                    base = t[k] if near is not None and near[k] else ground[k]
                    t[k] = max(base, f) * 20.0
                    diag[k] = 20.0
        for (a, b) in g.kind:
            if a not in index or b not in index:
                continue
            ia, ib = index[a], index[b]
            L = max(dist(g.nodes[a], g.nodes[b]), 5.0)
            wgt = weight / L ** 2
            diag[ia] += wgt
            diag[ib] += wgt
            rows += [ia, ib]
            cols += [ib, ia]
            vals += [-wgt, -wgt]
        A = coo_matrix((vals, (rows, cols)), shape=(len(nodes), len(nodes))).tocsr()
        A = A + coo_matrix((diag, (range(len(nodes)), range(len(nodes)))), shape=A.shape).tocsr()
        z = spsolve(A.tocsc(), t)
        for n, f in self.floors.items():                  # the floor is a floor, not a pull
            if n in index:
                z[index[n]] = max(z[index[n]], f)
        self.node_z = {n: float(z[index[n]]) for n in nodes}
        self._seg = None

    def edge_z(self, a: int, b: int, p: Point) -> float:
        pa, pb = self.graph.nodes[a], self.graph.nodes[b]
        L2 = (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - pa[0]) * (pb[0] - pa[0]) + (p[1] - pa[1]) * (pb[1] - pa[1])) / L2))
        return self.node_z[a] + (self.node_z[b] - self.node_z[a]) * t

    def street_z(self, p: Point) -> float:
        """Height of the nearest street centre line (its graded surface, before the layer offsets)."""
        g = self.graph
        best, bz = math.inf, None
        for pad in (40.0, 120.0, 400.0):
            for (a, b) in g.edges_near(p, p, pad):
                pa, pb = g.nodes[a], g.nodes[b]
                L2 = (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2
                t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - pa[0]) * (pb[0] - pa[0]) + (p[1] - pa[1]) * (pb[1] - pa[1])) / L2))
                q = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
                d = dist(p, q)
                if d < best:
                    best, bz = d, self.node_z[a] + (self.node_z[b] - self.node_z[a]) * t
            if bz is not None:
                return bz
        return float(self.hf(*p))

    def surface_z(self, pts) -> list[float]:
        """Height of the street surface at each point: the graded centre-line heights of the streets near it,
        blended by distance (Gaussian, SURFACE_SIGMA). Along a street away from junctions it is that street's
        own ramp; round a junction the streets' grades blend smoothly, so streets that meet at different
        grades join without steps. The same surface carries streets, junctions, markings and sidewalks."""
        if not len(pts):
            return []
        if self._seg is None:
            g = self.graph
            edges = sorted(g.kind)
            A = np.array([g.nodes[a] for a, _ in edges])
            B = np.array([g.nodes[b] for _, b in edges])
            ZA = np.array([self.node_z[a] for a, _ in edges])
            ZB = np.array([self.node_z[b] for _, b in edges])
            self._seg = (A, B - A, ZA, ZB - ZA, np.maximum(((B - A) ** 2).sum(1), 1e-12))
        A, D, ZA, DZ, L2 = self._seg
        P = np.asarray(pts, float)[:, :2]
        out = np.empty(len(P))
        lo, hi = np.minimum(A, A + D), np.maximum(A, A + D)
        cell, reach = 60.0, 40.0                           # streets further than this hardly weigh in
        keys = np.floor(P / cell).astype(np.int64)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        ks = keys[order]
        cut = np.flatnonzero((np.diff(ks, axis=0) != 0).any(1)) + 1
        for grp in np.split(order, cut):
            cx, cy = keys[grp[0]] * cell
            near = np.flatnonzero((lo[:, 0] < cx + cell + reach) & (hi[:, 0] > cx - reach)
                                  & (lo[:, 1] < cy + cell + reach) & (hi[:, 1] > cy - reach))
            if not len(near):
                near = np.arange(len(A))
            Q = P[grp]
            rel = Q[:, None, :] - A[near][None]
            t = np.clip((rel * D[near][None]).sum(2) / L2[near][None], 0.0, 1.0)
            d2 = ((rel - t[..., None] * D[near][None]) ** 2).sum(2)
            z = ZA[near][None] + t * DZ[near][None]
            w = np.exp(-(d2 - d2.min(1, keepdims=True)) / SURFACE_SIGMA ** 2)   # relative to the nearest street
            out[grp] = (w * z).sum(1) / w.sum(1)
        return [float(v) for v in out]

    def grades(self) -> np.ndarray:
        g = self.graph
        return np.array([abs(self.node_z[a] - self.node_z[b]) / max(dist(g.nodes[a], g.nodes[b]), 1e-6)
                         for (a, b) in g.kind])

    # --- terraces and walls
    def add_terrace(self, poly: Polygon, ztop, group: int, offset: float) -> None:
        """A planar town surface. ztop(p) gives its base height at a vertex (constant for a lot, a plane for
        a park); group ties the terraces of one block together for the wall search."""
        if signed_area(poly) < 0:
            poly = poly[::-1]
        self.terraces.append({"poly": poly, "z": ztop, "group": group, "offset": offset,
                              "bbox": (min(p[0] for p in poly), max(p[0] for p in poly),
                                       min(p[1] for p in poly), max(p[1] for p in poly))})

    def build_walls(self, sidewalk_offset: float) -> None:
        """Retaining walls along terrace edges: against a lower neighbour, the wall faces it from the higher
        terrace; against a higher sidewalk, it faces into the terrace. Each step is walled once."""
        by_group: dict[int, list] = {}
        for t in self.terraces:
            by_group.setdefault(t["group"], []).append(t)
        for t in self.terraces:
            poly, zt = t["poly"], t["z"]
            for a, b in zip(poly, poly[1:] + poly[:1]):
                L = dist(a, b)
                if L < 0.3:
                    continue
                nx_, ny_ = (b[1] - a[1]) / L, -(b[0] - a[0]) / L          # outward (polygon is counter-clockwise)
                m = ((a[0] + b[0]) / 2 + nx_ * 0.4, (a[1] + b[1]) / 2 + ny_ * 0.4)
                other = None
                for o in by_group.get(t["group"], []):
                    if o is t:
                        continue
                    x0, x1, y0, y1 = o["bbox"]
                    if x0 <= m[0] <= x1 and y0 <= m[1] <= y1 and point_in_polygon(m[0], m[1], o["poly"]):
                        other = o
                        break
                za, zb = zt(a), zt(b)
                if other is not None:
                    oa, ob = other["z"](a), other["z"](b)
                    if za - oa > WALL_MIN or zb - ob > WALL_MIN:   # this one is higher: it carries the wall
                        self._wall(a, b, oa - 0.2, ob - 0.2, za + t["offset"], zb + t["offset"])
                    continue
                pa = (a[0] + nx_ * 0.4, a[1] + ny_ * 0.4)
                pb = (b[0] + nx_ * 0.4, b[1] + ny_ * 0.4)
                sa, sb = self.street_z(pa), self.street_z(pb)
                if za - sa > WALL_MIN or zb - sb > WALL_MIN:
                    self._wall(a, b, sa - 0.2, sb - 0.2, za + t["offset"], zb + t["offset"])
                elif sa - za > WALL_MIN or sb - zb > WALL_MIN:
                    self._wall(b, a, zb - 0.2, za - 0.2, sb + sidewalk_offset, sa + sidewalk_offset)

    def _wall(self, a, b, za0, zb0, za1, zb1):
        """A vertical face from a-b at the bottom heights to a-b at the top heights (a triangle when one end
        has no height)."""
        za0, zb0 = min(za0, za1), min(zb0, zb1)
        A0, B0, B1, A1 = [a[0], a[1], za0], [b[0], b[1], zb0], [b[0], b[1], zb1], [a[0], a[1], za1]
        if za1 - za0 < 0.01:
            self.walls.append([A0, B0, B1])
        elif zb1 - zb0 < 0.01:
            self.walls.append([A0, B0, A1])
        else:
            self.walls.append([A0, B0, B1, A1])

    def wall_heights(self) -> list[float]:
        return [max(v[2] for v in w) - min(v[2] for v in w) for w in self.walls]

    def walls_mesh(self) -> dict | None:
        if not self.walls:
            return None
        verts = [[round(c, 3) for c in v] for q in self.walls for v in q]
        faces, k = [], 0
        for q in self.walls:
            faces.append(list(range(k, k + len(q))))
            k += len(q)
        xs, ys, zs = zip(*verts)
        return {"verts": verts, "faces": faces, "face_materials": [0] * len(faces),
                "materials": [{"role": "wall", "color": COLORS["wall"]}],
                "bbox": [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)],
                "radius": max(abs(min(xs)), abs(max(xs)), abs(min(ys)), abs(max(ys))),
                "source": {"generator": "urban", "kind": "retaining_walls"}}

    # --- the ground under and around the town
    def conform(self) -> Heightfield:
        """The ground cut and filled to sit SINK under every town surface, blending back to the natural
        ground over BLEND metres outside the town; the river channel keeps its carved shape."""
        from scipy.ndimage import distance_transform_edt, minimum_filter

        hf = self.hf
        polys = [[(p[0], p[1]) for p in s] for s in self.surfaces]
        planes = plane_fits(self.surfaces)
        labels = list(range(1, len(polys) + 1))
        lab = _rasterise(polys + self.exclude, hf, labels + [0] * len(self.exclude))
        X, Y = hf.grid()
        P = np.array([(0.0, 0.0, 0.0)] + planes)
        T = P[lab, 0] * X + P[lab, 1] * Y + P[lab, 2]
        town = lab > 0
        if not town.any():
            return Heightfield(hf.x0, hf.y0, hf.cell, hf.h.copy())
        T = np.where(town, T, np.inf)
        T = minimum_filter(T, size=3, mode="nearest")          # under every surface a cell touches
        town = np.isfinite(T)
        d, (nj, ni) = distance_transform_edt(~town, sampling=hf.cell, return_indices=True)
        Tn = T[nj, ni] - SINK
        t = smoothstep((d - hf.cell) / BLEND)
        h = Tn + (hf.h - Tn) * t
        if self.exclude:                                        # the channel and its banks keep the valley
            keep = _rasterise(self.exclude, hf) > 0
            h = np.where(keep & ~town, np.minimum(h, hf.h), h)
        # the blend takes each cell's nearest town height, which steps where the nearest cell changes:
        # smooth the ground outside the town (the town cells keep their heights)
        from scipy.ndimage import binary_dilation, gaussian_filter
        fixed = binary_dilation(town, iterations=1)
        h = np.where(fixed, h, gaussian_filter(h, 1.5, mode="nearest"))
        # cells are coarser than thin strips and small lots: also hold the four grid points around points
        # every few metres along each surface's edges under it, so the ground cannot show through
        xs, ys, zs = [], [], []
        for surf, (a, b, c) in zip(self.surfaces, planes):
            pts = [(p[0], p[1]) for p in surf]
            for p, q in zip(pts, pts[1:] + pts[:1]):
                n = max(1, int(dist(p, q) / 3.0))
                for k in range(n):
                    x, y = p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n
                    xs.append(x)
                    ys.append(y)
                    zs.append(a * x + b * y + c)
            cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            xs.append(cx)
            ys.append(cy)
            zs.append(a * cx + b * cy + c)
        if xs:
            ny, nx = h.shape
            fx = np.clip((np.array(xs) - hf.x0) / hf.cell, 0, nx - 1.000001)
            fy = np.clip((np.array(ys) - hf.y0) / hf.cell, 0, ny - 1.000001)
            i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
            cap = np.array(zs) - SINK
            for dj in (0, 1):
                for di in (0, 1):
                    np.minimum.at(h, (j + dj, i + di), cap)
        for poly, floor in self.cuts:                           # e.g. the sea in front of a quay wall
            m = _rasterise([poly], hf) > 0
            h = np.where(m, np.minimum(h, np.minimum(hf.h, floor)), h)
        return Heightfield(hf.x0, hf.y0, hf.cell, h)
