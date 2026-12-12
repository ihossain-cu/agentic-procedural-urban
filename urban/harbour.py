"""The harbour basin of a waterfront of kind harbour: sheltered water in front of the quay.

    site        a stretch of the quay wall BASIN_LENGTH long: beside the river mouth (on the side nearer
                the town centre) when the river meets the sea in town, else the stretch nearest the centre
    basin       the sea floor in front of that stretch dredged to BASIN_FLOOR, out past the breakwater
    breakwater  a rubble mound with a concrete crest walk. It leaves the quay wall at the end of the basin
                away from the river mouth, runs straight out BASIN_DEPTH metres, turns (a chamfered corner)
                and runs back along the shore, leaving the harbour mouth open over MOUTH of the basin's
                length. A small beacon tower stands on its head
    jetties     2-4 timber decks on posts, square off the quay wall into the sheltered part of the basin

The basin lies seaward of the quay, so the streets, blocks and lots are exactly those of kind quay: the
harbour only adds water-side structures. Every structure is one raw mesh in world coordinates
(Town.terrain, source kinds "breakwater" and "jetties"); no new scene keys.

Positions along the quay are arc lengths s along the wall line (Waterfront.edge); d is the distance out
to sea from it. Plain Python. CitySpec.waterfront.kind picks the harbour; every number is here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .bridges import _Mesh
from .geom2d import Point, dist, point_in_polygon, segment_intersection
from .terrain import SEA

BASIN_LENGTH = 170.0    # quay wall inside the harbour (m)
BASIN_MIN = 90.0        # no basin on a stretch of quay shorter than this (m)
BASIN_DEPTH = 65.0      # the breakwater's centre line runs this far out from the quay wall (m)
BASIN_FLOOR = -3.5      # dredged floor of the basin (m)
BASIN_MARGIN = 12.0     # the dredged area reaches this far past the breakwater and the basin's ends (m)
MOUTH = 0.35            # share of the basin length left open between the breakwater head and the shore
CREST = 5.0             # breakwater crest width (m)
CREST_TOP = 2.8         # ... and its height above the sea (m)
SLOPE = 1.5             # rubble side slope, horizontal per vertical
CORNER = 16.0           # the breakwater's turn is cut across this far from the corner each way (m)
STATION = 12.0          # spacing of the breakwater's cross-sections along its line (m)
BEACON = (2.0, 5.0, 1.2)    # beacon tower: width, height of the tower, height of the lantern (m)
JETTY_WIDTH = 3.0
JETTY_LENGTH = 32.0     # clear of the breakwater's inner toe (m)
JETTY_SPACING = 30.0    # one jetty per this much sheltered quay, 2-4 of them (m)
JETTY_DROP = 0.3        # jetty decks stand this far below the quay (m)
DECK = 0.35             # deck thickness (m)
POST = 0.3              # post width (m)
POST_EVERY = 4.5        # post spacing along each side of a jetty (m)
END_CLEAR = (25.0, 8.0)     # jetties start this far from the breakwater's root and end this far past its head (m)
COLORS = {"rubble": "#8b857a", "concrete": "#bdb8ac", "beacon": "#e6e1d6", "lantern": "#b5463a",
          "deck": "#8a6a48", "post": "#5e4a36"}


@dataclass
class Basin:
    """Where the harbour is: the basin runs from s_root (the breakwater's root) to s_open (the open end,
    towards the river mouth if there is one), along the quay wall."""
    s_root: float
    s_open: float

    @property
    def length(self) -> float:
        return abs(self.s_open - self.s_root)

    @property
    def lo(self) -> float:
        return min(self.s_root, self.s_open)

    @property
    def hi(self) -> float:
        return max(self.s_root, self.s_open)


class Quayline:
    """The quay wall line by arc length: at(s, d) is the point d metres out to sea from the wall at s."""

    def __init__(self, wf):
        self.pts, self.inland = wf.edge, wf.inland
        self.S = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.S.append(self.S[-1] + dist(a, b))

    @property
    def length(self) -> float:
        return self.S[-1]

    def _seg(self, s: float) -> tuple[int, float]:
        s = max(0.0, min(self.S[-1], s))
        k = 0
        while k < len(self.S) - 2 and self.S[k + 1] < s:
            k += 1
        L = self.S[k + 1] - self.S[k]
        return k, 0.0 if L == 0 else (s - self.S[k]) / L

    def at(self, s: float, d: float = 0.0) -> Point:
        k, t = self._seg(s)
        a, b = self.pts[k], self.pts[k + 1]
        na, nb = self.inland[k], self.inland[k + 1]
        nx, ny = na[0] + (nb[0] - na[0]) * t, na[1] + (nb[1] - na[1]) * t
        L = math.hypot(nx, ny) or 1.0
        return (a[0] + (b[0] - a[0]) * t - nx / L * d, a[1] + (b[1] - a[1]) * t - ny / L * d)

    def seaward(self, s: float) -> Point:
        p, q = self.at(s, 0.0), self.at(s, 1.0)
        return (q[0] - p[0], q[1] - p[1])

    def locate(self, p: Point) -> float:
        """Arc length of the point of the line nearest p."""
        best = (math.inf, 0.0)
        for k, (a, b) in enumerate(zip(self.pts, self.pts[1:])):
            L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L2))
            d = dist(p, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            if d < best[0]:
                best = (d, self.S[k] + t * (self.S[k + 1] - self.S[k]))
        return best[1]


def _runs(line: Quayline, pieces) -> list[tuple[float, float]]:
    """Stretches of quay wall with no gap (the river mouth): [(s from, s to)]."""
    ks = sorted({k for k, _, _ in pieces})
    out = []
    for k in ks:
        if out and out[-1][1] == k:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1])
    return [(line.S[a], line.S[b]) for a, b in out]


def basin_site(wf, pieces, river: list[Point] | None, centre: Point) -> Basin | None:
    """Where the basin goes, or None when no stretch of quay is BASIN_MIN long."""
    line = Quayline(wf)
    runs = [r for r in _runs(line, pieces) if r[1] - r[0] >= BASIN_MIN]
    if not runs:
        return None
    mouth = None
    if river:
        for a, b in zip(river, river[1:]):
            for p, q in zip(line.pts, line.pts[1:]):
                hit = segment_intersection(a, b, p, q)
                if hit:
                    t = hit[0]
                    mouth = line.locate((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                    break
            if mouth is not None:
                break
    if mouth is not None:                           # beside the river mouth, on the side nearer the centre
        options = []
        for lo, hi in runs:
            L = min(BASIN_LENGTH, hi - lo)
            if abs(hi - mouth) < 60.0:
                options.append(Basin(hi - L, hi))     # root upstream of the mouth along the quay, open end at it
            if abs(lo - mouth) < 60.0:
                options.append(Basin(lo + L, lo))
        if options:
            return min(options, key=lambda b: dist(line.at((b.lo + b.hi) / 2), centre))
    s_c = line.locate(centre)                       # else in front of the town centre
    lo, hi = min(runs, key=lambda r: 0.0 if r[0] <= s_c <= r[1] else min(abs(r[0] - s_c), abs(r[1] - s_c)))
    L = min(BASIN_LENGTH, hi - lo)
    a = max(lo, min(hi - L, s_c - L / 2))
    return Basin(a + L, a)


def basin_cut(wf, basin: Basin, back: float) -> list[Point]:
    """The area dredged to BASIN_FLOOR: from `back` metres behind the wall out past the breakwater."""
    line = Quayline(wf)
    lo, hi = basin.lo - BASIN_MARGIN, basin.hi + BASIN_MARGIN
    n = max(2, int(math.ceil((hi - lo) / 10.0)) + 1)
    ss = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    far = BASIN_DEPTH + CREST / 2 + SLOPE * (CREST_TOP - BASIN_FLOOR) + BASIN_MARGIN
    return [line.at(s, -back) for s in ss] + [line.at(s, far) for s in reversed(ss)]


def breakwater_line(wf, basin: Basin) -> list[Point]:
    """The breakwater's centre line, from the quay wall to its head."""
    line = Quayline(wf)
    r, sgn = basin.s_root, (1.0 if basin.s_open > basin.s_root else -1.0)
    D, C = BASIN_DEPTH, CORNER
    pts = []
    out = D - C - 1.0
    n = max(1, int(math.ceil(out / STATION)))
    pts += [line.at(r, 1.0 + out * i / n) for i in range(n + 1)]
    run = (1.0 - MOUTH) * basin.length - C
    n = max(1, int(math.ceil(run / STATION)))
    pts += [line.at(r + sgn * (C + run * i / n), D) for i in range(n + 1)]
    return pts


def _mitres(pts: list[Point]) -> list[Point]:
    """At each point, the horizontal offset vector to the left of the line for an offset of 1 m (a mitre:
    longer than 1 at a bend, so offset sides stay parallel to the line)."""
    out = []
    n = len(pts)
    for i in range(n):
        ds = []
        for a, b in ((pts[max(0, i - 1)], pts[i]), (pts[i], pts[min(n - 1, i + 1)])):
            L = dist(a, b)
            if L > 1e-9:
                ds.append(((b[0] - a[0]) / L, (b[1] - a[1]) / L))
        tx, ty = sum(d[0] for d in ds), sum(d[1] for d in ds)
        L = math.hypot(tx, ty) or 1.0
        tx, ty = tx / L, ty / L
        m = (-ty, tx)
        c = max(0.5, abs(m[0] * -ds[0][1] + m[1] * ds[0][0]))      # cos of half the turn
        out.append((m[0] / c, m[1] / c))
    return out


def breakwater_mesh(pts: list[Point], ground) -> dict:
    """A rubble mound along pts: sloping sides from below the sea bed up to a flat concrete crest, end caps,
    and a beacon on the head. ground(x, y) is the sea bed (the finished heightfield)."""
    m = _Mesh()
    zc = SEA + CREST_TOP
    w = CREST / 2
    mit = _mitres(pts)
    secs = []
    for p, l in zip(pts, mit):
        zb = min(ground(*p), SEA - 1.0) - 0.5
        b = w + SLOPE * (zc - zb)
        at = lambda o, z: (p[0] + l[0] * o, p[1] + l[1] * o, z)
        secs.append((at(b, zb), at(w, zc), at(-w, zc), at(-b, zb)))
    for i in range(len(pts) - 1):
        A, B = secs[i], secs[i + 1]
        l = mit[i]
        m.face([A[0], B[0], B[1], A[1]], 0, (l[0], l[1], 0.6))
        m.face([A[1], B[1], B[2], A[2]], 1, (0, 0, 1))
        m.face([A[2], B[2], B[3], A[3]], 0, (-l[0], -l[1], 0.6))
    for i, j in ((0, 1), (-1, -2)):                       # end caps, facing along the line away from it
        p, q = pts[i], pts[j]
        m.face(list(secs[i]), 0, (p[0] - q[0], p[1] - q[1], 0))
    p, q = pts[-1], pts[-2]                               # the beacon, on the head
    u = ((p[0] - q[0]) / (dist(p, q) or 1.0), (p[1] - q[1]) / (dist(p, q) or 1.0))
    c = (p[0] - u[0] * BEACON[0], p[1] - u[1] * BEACON[0])
    h = BEACON[0] / 2
    base = [(c[0] + sx * h * u[0] - sy * h * u[1], c[1] + sx * h * u[1] + sy * h * u[0])
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    m.box(base, [zc] * 4, [zc + BEACON[1]] * 4, 2)
    k = 0.8
    lamp = [(c[0] + (q[0] - c[0]) * k, c[1] + (q[1] - c[1]) * k) for q in base]
    m.box(lamp, [zc + BEACON[1]] * 4, [zc + BEACON[1] + BEACON[2]] * 4, 3)
    return _raw(m, [("rubble", COLORS["rubble"]), ("concrete", COLORS["concrete"]),
                    ("beacon", COLORS["beacon"]), ("lantern", COLORS["lantern"])], "breakwater")


def jetty_positions(wf, basin: Basin) -> list[float]:
    """Arc lengths of the jetties: evenly along the sheltered part of the basin, from END_CLEAR[0] past the
    breakwater's root to just past where its head lies off the quay (not out in the harbour mouth)."""
    sgn = 1.0 if basin.s_open > basin.s_root else -1.0
    head = Quayline(wf).locate(breakwater_line(wf, basin)[-1])
    a = basin.s_root + sgn * END_CLEAR[0]
    b = head + sgn * END_CLEAR[1]
    b = basin.s_open - sgn * END_CLEAR[1] if (b - basin.s_open) * sgn > -END_CLEAR[1] else b
    span = (b - a) * sgn
    if span <= 0:
        return []
    n = max(2, min(4, int(round(span / JETTY_SPACING))))
    return [a + sgn * span * (i + 0.5) / n for i in range(n)]


def jetties_mesh(wf, basin: Basin, quay_top, ground) -> tuple[dict | None, int]:
    """Timber jetties square off the quay wall: a deck JETTY_DROP below the quay on two rows of posts down
    into the sea bed. quay_top(s) is the quay's height at arc length s. Returns (mesh, count)."""
    line = Quayline(wf)
    m = _Mesh()
    count = 0
    for s in jetty_positions(wf, basin):
        r = line.at(s, 0.15)                          # in front of the coping's overhang
        o = line.seaward(s)
        L = math.hypot(*o) or 1.0
        o = (o[0] / L, o[1] / L)
        l = (-o[1], o[0])
        top = quay_top(s) - JETTY_DROP
        hw = JETTY_WIDTH / 2
        pt = lambda d, x: (r[0] + o[0] * d + l[0] * x, r[1] + o[1] * d + l[1] * x)
        m.box([pt(0, -hw), pt(JETTY_LENGTH, -hw), pt(JETTY_LENGTH, hw), pt(0, hw)], [top - DECK] * 4, [top] * 4, 0)
        n = int(JETTY_LENGTH // POST_EVERY)
        for i in range(1, n + 1):
            d = min(i * POST_EVERY, JETTY_LENGTH - POST)
            for x in (-hw + POST, hw - POST):
                c = pt(d, x)
                bed = min(ground(*c), SEA - 1.0) - 0.5
                h = POST / 2
                base = [(c[0] + sx * h * o[0] + sy * h * l[0], c[1] + sx * h * o[1] + sy * h * l[1])
                        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                m.box(base, [bed] * 4, [top - DECK] * 4, 1)
        count += 1
    if not count:
        return None, 0
    return _raw(m, [("deck", COLORS["deck"]), ("post", COLORS["post"])], "jetties"), count


def quay_top_along(wf, pieces, offset: float):
    """quay_top(s): the apron's surface height along the wall line, from the apron pieces."""
    line = Quayline(wf)
    tops = {}
    for k, quad, zs in pieces:
        a, b = wf.edge[k], wf.edge[k + 1]
        if a in quad and b in quad:
            tops[k] = (zs[quad.index(a)] + offset, zs[quad.index(b)] + offset)

    def top(s):
        k, t = line._seg(s)
        if k not in tops:
            near = min(tops, key=lambda j: abs(j - k))
            return sum(tops[near]) / 2
        za, zb = tops[k]
        return za + (zb - za) * t
    return top


def _raw(m: _Mesh, mats, kind: str) -> dict:
    xs, ys, zs = zip(*m.verts)
    return {"verts": m.verts, "faces": m.faces, "face_materials": m.fm,
            "materials": [{"role": r, "color": c} for r, c in mats],
            "bbox": [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)],
            "radius": max(abs(min(xs)), abs(max(xs)), abs(min(ys)), abs(max(ys))),
            "source": {"generator": "urban", "kind": kind}}


def in_basin(p: Point, wf, basin: Basin) -> bool:
    """Whether p lies on the water of the basin (between the quay wall and the breakwater line)."""
    line = Quayline(wf)
    ring = [line.at(s, 0.0) for s in (basin.lo, basin.hi)] + [line.at(s, BASIN_DEPTH) for s in (basin.hi, basin.lo)]
    return point_in_polygon(p[0], p[1], ring)
