"""Waterfronts: a coastal town that reaches the water.

Without a waterfront a coastal town's streets stop at the 1 m contour, and since blocks are only the
land that streets enclose, the last row of streets never closes and the town ends 30-100 m short of the
sea. A waterfront puts a street along the shore before the side streets grow:

    shoreline       the sea-level contour of the natural ground, smoothed, with the river mouth bridged
                    over, cut to the town and its edge
    harbour street  a main road parallel to the shore, inland of it by the quay's width. It joins the
                    street graph before the side streets grow, so main roads end on it, side streets run
                    down to it and blocks close against it
    quay            (kind quay or harbour) a paved apron from the street to the water at the street's
                    height, with a vertical stone quay wall down below the sea floor and a coping on top.
                    The sea floor in front is dredged so the wall stands in water
    promenade       a narrower walk along the shore with a low sea wall, and a sand beach below it

The harbour street sits at least QUAY_TOP above the sea. Everything here is plain Python and numpy
(scipy, scikit-image for the contour). CitySpec.waterfront picks the kind; every number is here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geom2d import Point, Polygon, dist, point_in_polygon, point_segment_distance, segment_intersection

KINDS = ("promenade", "quay", "harbour")
BRIDGES = ("plain", "beam", "arch")

# per kind: wall line inland of the shoreline, apron width (wall to the street's edge), the sea floor in
# front of the wall (None: the natural ground, a beach) and the role of the apron
LAYOUT = {
    "promenade": dict(edge=14.0, apron=6.0, floor=None, role="promenade"),
    "quay": dict(edge=0.0, apron=10.0, floor=-3.0, role="quay"),
    "harbour": dict(edge=0.0, apron=10.0, floor=-3.0, role="quay"),
}
ROAD_END = 35.0         # main roads turn straight down to the harbour street within this distance of it (m)
QUAY_TOP = 2.0          # the harbour street and quay stand at least this high above the sea (m)
STREET_KIND = "main"    # the harbour street is a main road: wide, kept when dead ends are pruned
SAMPLE = 20.0           # spacing of the shoreline points (m)
SMOOTH = 2.0            # gaussian smoothing of the ground before the contour (grid cells)
RIVER_GAP = 20.0        # the river and this much of its banks are bridged over when finding the shore (m)
EXTEND = 2              # shoreline points kept beyond the town edge at each end
DREDGE_BACK = 6.5       # the dredged strip reaches this far behind the wall, under the apron (m)
DREDGE_OUT = 25.0       # ... and this far out to sea (m)
COPING = (0.6, 0.15, 0.2)   # coping stone: width behind the wall face, overhang, height (m)
BEACH_WIDTH = 70.0      # promenade: sand from the sea wall this far towards the sea (m)
COLORS = {"quay": "#b9ae98", "promenade": "#cdbf9f", "wall": "#8f877b", "coping": "#c4bcae", "sand": "#d8c99a"}


@dataclass
class WaterfrontSettings:
    """Numbers behind CitySpec.waterfront. kind: promenade, quay or harbour; bridges: plain, beam or arch."""
    kind: str = "quay"
    bridges: str = "plain"

    @property
    def layout(self) -> dict:
        return LAYOUT[self.kind]


@dataclass
class Waterfront:
    """The waterfront of one town, in plan: shoreline, wall line and harbour street (lists of points, one
    end of the town to the other), the unit inland normal at each point, and the polygon on the sea side
    of the harbour street (where no other street may go)."""
    settings: WaterfrontSettings
    shore: list[Point]
    inland: list[Point]
    edge: list[Point]
    street: list[Point]
    sea_side: Polygon
    basin: object = None        # urban.harbour.Basin, kind harbour only (set when the quay is laid)

    def offset(self, d: float) -> list[Point]:
        """The shoreline moved d metres inland (negative: out to sea)."""
        return [(p[0] + n[0] * d, p[1] + n[1] * d) for p, n in zip(self.shore, self.inland)]

    def seaward(self, p: Point) -> bool:
        return point_in_polygon(p[0], p[1], self.sea_side)

    def beyond_wall(self, p: Point) -> bool:
        """Whether p lies seaward of the wall line (the quay wall or sea wall), past the end of the town's
        own shore as well."""
        if getattr(self, "_beyond", None) is None or self._beyond[0] is not self.edge:
            self._beyond = (self.edge, _sea_polygon(self.edge, self.sea_side))
        return point_in_polygon(p[0], p[1], self._beyond[1])

    def street_hit(self, p: Point, q: Point) -> Point | None:
        """Where segment p-q first crosses the harbour street, or None."""
        best = None
        for a, b in zip(self.street, self.street[1:]):
            hit = segment_intersection(p, q, a, b)
            if hit and (best is None or hit[0] < best[0]):
                best = hit
        if best is None:
            return None
        t = best[0]
        return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)

    def distance_to_street(self, p: Point) -> float:
        return min(point_segment_distance(p, a, b) for a, b in zip(self.street, self.street[1:]))

    def nearest_on_street(self, p: Point) -> Point:
        best, out = math.inf, self.street[0]
        for a, b in zip(self.street, self.street[1:]):
            L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L2))
            q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            d = dist(p, q)
            if d < best:
                best, out = d, q
        return out

    def road_blocked(self, p: Point) -> bool:
        """A main road stops when it comes this close to the harbour street (or passes it)."""
        return self.seaward(p) or self.distance_to_street(p) < ROAD_END

    def road_end(self, prev: Point, p: Point) -> Point:
        """Where a main road that stopped at p joins the harbour street: where its last step crossed it,
        else straight across to the nearest point of it (so it does not meet it at a glancing angle)."""
        x = self.street_hit(prev, p)
        return x if x is not None else self.nearest_on_street(p if not self.seaward(p) else prev)


# ------------------------------------------------------------------ the shoreline

def shoreline(hf, d_river: np.ndarray | None, river_half: float, boundary: Polygon) -> list[Point] | None:
    """The sea-level contour of the smoothed ground (river mouth bridged over), resampled every SAMPLE
    metres: the longest run of it inside the town edge, plus EXTEND points beyond each end. None when the
    sea does not reach the town."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from skimage.measure import find_contours

    from .terrain import SEA

    h = hf.h
    if d_river is not None:                       # the river's cells take the height of the nearest bank
        wet = d_river < river_half + RIVER_GAP
        if wet.any() and not wet.all():
            _, (nj, ni) = distance_transform_edt(wet, return_indices=True)
            h = h[nj, ni]
    h = gaussian_filter(h, SMOOTH, mode="nearest")
    best, best_in = None, 0
    for c in find_contours(h, SEA):
        pts = np.c_[hf.x0 + c[:, 1] * hf.cell, hf.y0 + c[:, 0] * hf.cell]
        line = _resample(pts, SAMPLE)
        inside = [point_in_polygon(x, y, boundary) for x, y in line]
        run = _longest_run(inside)
        if run and run[1] - run[0] > best_in:
            best_in = run[1] - run[0]
            i0, i1 = max(0, run[0] - EXTEND), min(len(line), run[1] + EXTEND)
            best = [(round(float(x), 3), round(float(y), 3)) for x, y in line[i0:i1]]
    if best is None or len(best) < 3:
        return None
    return best


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < step:
        return pts[[0, -1]]
    n = int(s[-1] // step) + 1
    t = np.linspace(0.0, s[-1], n)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def _longest_run(flags: list[bool]) -> tuple[int, int] | None:
    best, start = None, None
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _normals(line: list[Point]) -> list[Point]:
    """Unit normal at each point (to the left of the direction of travel), averaged over its segments."""
    out = []
    n = len(line)
    for i in range(n):
        a, b = line[max(0, i - 1)], line[min(n - 1, i + 1)]
        L = dist(a, b) or 1.0
        out.append((-(b[1] - a[1]) / L, (b[0] - a[0]) / L))
    return out


def _untangle(base: list[Point], moved: list[Point]) -> list[int]:
    """Indices of moved points to keep: drop those where an offset line turns back on itself (a bend
    tighter than the offset)."""
    keep = [0]
    for i in range(1, len(moved)):
        j = keep[-1]
        d0 = (base[i][0] - base[j][0], base[i][1] - base[j][1])
        d1 = (moved[i][0] - moved[j][0], moved[i][1] - moved[j][1])
        if d0[0] * d1[0] + d0[1] * d1[1] > 0.25 * math.hypot(*d0) * math.hypot(*d1):
            keep.append(i)
    return keep


def plan_waterfront(ws: WaterfrontSettings, hf, d_river, river_half: float, boundary: Polygon,
                    coast: float, radius: float) -> Waterfront | None:
    """The waterfront's lines in plan for a coastal town, or None if the sea does not reach the town."""
    from .streets import WIDTH

    shore = shoreline(hf, d_river, river_half, boundary)
    if shore is None:
        return None
    normals = _normals(shore)
    votes = sum(hf(p[0] + 10 * n[0], p[1] + 10 * n[1]) - hf(p[0] - 10 * n[0], p[1] - 10 * n[1])
                for p, n in zip(shore, normals))
    if votes < 0:
        normals = [(-n[0], -n[1]) for n in normals]
    lay = ws.layout
    d_street = lay["edge"] + lay["apron"] + WIDTH[STREET_KIND] / 2
    street = [(p[0] + n[0] * d_street, p[1] + n[1] * d_street) for p, n in zip(shore, normals)]
    keep = _untangle(shore, street)
    shore = [shore[i] for i in keep]
    normals = [normals[i] for i in keep]
    street = [street[i] for i in keep]
    wf = Waterfront(ws, shore, normals, [], street, [])
    wf.edge = wf.offset(lay["edge"])
    # the sea side: the street, carried on past both ends, then closed far out at sea
    u0 = _unit(street[1], street[0])
    u1 = _unit(street[-2], street[-1])
    far = 3.0 * radius
    s = (math.cos(coast) * far, math.sin(coast) * far)
    a = (street[0][0] + u0[0] * far, street[0][1] + u0[1] * far)
    b = (street[-1][0] + u1[0] * far, street[-1][1] + u1[1] * far)
    wf.sea_side = [a] + street + [b, (b[0] + s[0], b[1] + s[1]), (a[0] + s[0], a[1] + s[1])]
    return wf


def _sea_polygon(line: list[Point], sea_side: Polygon) -> Polygon:
    """The polygon on the sea side of a line along the shore: the line, carried on past both ends, then
    closed far out at sea by the far corners of sea_side."""
    far = dist(sea_side[0], sea_side[-1])                 # as far as sea_side reaches out to sea
    u0, u1 = _unit(line[1], line[0]), _unit(line[-2], line[-1])
    a = (line[0][0] + u0[0] * far, line[0][1] + u0[1] * far)
    b = (line[-1][0] + u1[0] * far, line[-1][1] + u1[1] * far)
    return [a] + list(line) + [b] + [sea_side[-2], sea_side[-1]]


def _unit(p: Point, q: Point) -> Point:
    """Unit vector from p to q."""
    L = dist(p, q) or 1.0
    return ((q[0] - p[0]) / L, (q[1] - p[1]) / L)


# ------------------------------------------------------------------ the quay or promenade, after grading

def apron(wf: Waterfront, street_z, skip) -> list[tuple[int, list[Point], list[float]]]:
    """The paved strip from the wall line to the harbour street's sea-side edge, one quad per shoreline
    segment, flat across at the street's height: [(segment index, 4 points counter-clockwise, 4 base
    heights)]. street_z(p) is the graded street height; skip(points) drops pieces (the river mouth)."""
    from .geom2d import signed_area

    lay = wf.settings.layout
    inner = wf.offset(lay["edge"] + lay["apron"])          # the street's sea-side edge
    out = []
    for k in range(len(wf.shore) - 1):
        quad = [wf.edge[k], wf.edge[k + 1], inner[k + 1], inner[k]]
        if skip(quad):
            continue
        za, zb = street_z(wf.street[k]), street_z(wf.street[k + 1])
        zs = [za, zb, zb, za]
        if signed_area(quad) < 0:
            quad, zs = quad[::-1], zs[::-1]
        out.append((k, quad, zs))
    return out


def walls(wf: Waterfront, pieces, natural, offset: float) -> dict | None:
    """The wall along the water edge of every apron piece, as one raw mesh in world coordinates: a vertical
    stone face from below the dredged sea floor (a quay) or from the beach (a promenade) up to the apron,
    and a coping stone along its top. Faces point out to sea (and up, for the coping top)."""
    from .terrain import SEA

    lay = wf.settings.layout
    verts, faces, fm = [], [], []
    w, over, ch = COPING

    def face(pts, mat):
        faces.append(list(range(len(verts), len(verts) + len(pts))))
        verts.extend([[round(c, 3) for c in v] for v in pts])
        fm.append(mat)

    for k, quad, zs in pieces:
        a, b = wf.edge[k], wf.edge[k + 1]
        if dist(a, b) < 0.5:
            continue
        ta = zs[quad.index(a)] + offset if a in quad else None
        tb = zs[quad.index(b)] + offset if b in quad else None
        if ta is None or tb is None:
            continue
        n = _mean(wf.inland[k], wf.inland[k + 1])
        n = (-n[0], -n[1])                                     # out to sea
        if dot_right(a, b, n) < 0:                             # a->b with the sea on its right
            a, b, ta, tb = b, a, tb, ta
        if lay["floor"] is None:                               # a sea wall standing on the beach
            ba = min(natural(*a), ta - 0.5) - 0.3
            bb = min(natural(*b), tb - 0.5) - 0.3
        else:                                                  # a quay wall founded below the dredged floor
            ba = bb = lay["floor"] - 0.8
        ba, bb = min(ba, SEA - 0.5), min(bb, SEA - 0.5)
        face([[a[0], a[1], ta], [a[0], a[1], ba], [b[0], b[1], bb], [b[0], b[1], tb]], 0)   # the stone face
        ao = (a[0] + n[0] * over, a[1] + n[1] * over)
        bo = (b[0] + n[0] * over, b[1] + n[1] * over)
        ai = (a[0] - n[0] * w, a[1] - n[1] * w)
        bi = (b[0] - n[0] * w, b[1] - n[1] * w)
        face([[ai[0], ai[1], ta + ch], [ao[0], ao[1], ta + ch], [bo[0], bo[1], tb + ch], [bi[0], bi[1], tb + ch]], 1)
        face([[ao[0], ao[1], ta + ch], [ao[0], ao[1], ta - 0.05], [bo[0], bo[1], tb - 0.05], [bo[0], bo[1], tb + ch]], 1)
        face([[bi[0], bi[1], tb + ch], [bi[0], bi[1], tb], [ai[0], ai[1], ta], [ai[0], ai[1], ta + ch]], 1)
    if not faces:
        return None
    xs, ys, zs_ = zip(*verts)
    return {"verts": verts, "faces": faces, "face_materials": fm,
            "materials": [{"role": "wall", "color": COLORS["wall"]}, {"role": "coping", "color": COLORS["coping"]}],
            "bbox": [min(xs), max(xs), min(ys), max(ys), min(zs_), max(zs_)],
            "radius": max(abs(min(xs)), abs(max(xs)), abs(min(ys)), abs(max(ys))),
            "source": {"generator": "urban", "kind": "quay_wall" if lay["floor"] is not None else "sea_wall"}}


def _mean(u: Point, v: Point) -> Point:
    x, y = u[0] + v[0], u[1] + v[1]
    L = math.hypot(x, y) or 1.0
    return (x / L, y / L)


def dot_right(a: Point, b: Point, n: Point) -> float:
    """Positive when n points to the right of a->b."""
    return (b[1] - a[1]) * n[0] - (b[0] - a[0]) * n[1]


def strip(wf: Waterfront, back: float, out: float) -> Polygon:
    """The band from `back` metres inland of the wall line to `out` metres out to sea."""
    e = wf.settings.layout["edge"]
    return wf.offset(e + back) + wf.offset(e - out)[::-1]


# ------------------------------------------------------------------ streets along the river mouth

BANK_STREET = 15.0      # river bank streets run this far from the water's edge (m)
BANK_REACH = 0.5        # ... from the harbour street inland for at most this share of the town radius


def river_bank_streets(wf: Waterfront, river: list[Point], half: float, graph, boundary: Polygon,
                       radius: float) -> list[list[Point]]:
    """A street along each bank of the river, from the harbour street inland to the first main road (or the
    town edge), so the land between the river mouth and the main roads is divided into blocks instead of
    one riverside park. The river runs out to sea, so its last points are downstream."""
    out = []
    normals = _normals(river)
    for side in (1, -1):
        line = [(p[0] + n[0] * side * (half + BANK_STREET), p[1] + n[1] * side * (half + BANK_STREET))
                for p, n in zip(river, normals)]
        line = line[::-1]                                     # from the sea, upstream
        pts: list[Point] = []
        for a, b in zip(line, line[1:]):
            if not pts:
                if wf.seaward(b):
                    continue
                x = wf.street_hit(a, b)
                if x is None:
                    break                                     # the bank does not meet the harbour street
                pts.append(x)
            if not point_in_polygon(b[0], b[1], boundary):
                break
            hit = graph.first_hit(pts[-1], b)
            if hit and hit[0] < 1.0 and graph.kind[graph.key(*hit[2])] == "main" and dist(hit[1], pts[0]) > 1.0:
                pts.append(hit[1])
                break
            pts.append(b)
            if sum(dist(p, q) for p, q in zip(pts, pts[1:])) > BANK_REACH * radius:
                break
        if len(pts) >= 2 and sum(dist(p, q) for p, q in zip(pts, pts[1:])) > 40.0:
            out.append(pts)
    return out


def trim_to_town(wf: Waterfront, graph) -> None:
    """Cut the harbour street back from each end to the last street that meets it, so it does not run on
    along an empty shore. The lines of wf are shortened to match (the last piece ends at that junction)."""
    def node_at(p):
        near = graph.nodes_near(p, 0.6)
        return min(near, key=lambda n: dist(graph.nodes[n], p)) if near else None

    ends = []
    for k0, step in ((0, 1), (len(wf.street) - 1, -1)):
        n = node_at(wf.street[k0])
        while n is not None and graph.degree(n) == 1:
            m = next(iter(graph.adj[n]))
            graph.remove_edge(n, m)
            n = m
        ends.append(None if n is None else graph.nodes[n])
    if any(e is None for e in ends):
        return
    # where each end junction lies along the street: segment index and fraction
    def locate(p):
        best = (math.inf, 0, 0.0)
        for k, (a, b) in enumerate(zip(wf.street, wf.street[1:])):
            L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L2))
            d = dist(p, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            if d < best[0]:
                best = (d, k, t)
        return best[1] + best[2]

    s0, s1 = sorted((locate(ends[0]), locate(ends[1])))
    if s1 - s0 < 1e-6:
        return

    def at(line, s):
        k = min(int(math.floor(s)), len(line) - 2)
        t = s - k
        a, b = line[k], line[k + 1]
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    def cut(line, unit_vectors=False):
        out = [at(line, s0)] + [line[k] for k in range(int(math.floor(s0)) + 1, int(math.ceil(s1)))] + [at(line, s1)]
        if unit_vectors:
            out = [_mean(v, v) for v in out]
        return out

    wf.shore, wf.street, wf.inland = cut(wf.shore), cut(wf.street), cut(wf.inland, True)
    wf.edge = wf.offset(wf.settings.layout["edge"])
