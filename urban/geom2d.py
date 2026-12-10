"""Small 2-D geometry kit in plain Python: segments, polygons, offsets. No dependencies."""

from __future__ import annotations

import math

Point = tuple[float, float]
Polygon = list[Point]
EPS = 1e-9


def sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def add(a: Point, b: Point) -> Point:
    return a[0] + b[0], a[1] + b[1]


def mul(a: Point, s: float) -> Point:
    return a[0] * s, a[1] * s


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(angle: float) -> Point:
    return math.cos(angle), math.sin(angle)


def heading(a: Point, b: Point) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two directions (radians), in [0, pi]."""
    d = (a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def segment_intersection(p: Point, q: Point, a: Point, b: Point) -> tuple[float, float] | None:
    """Parameters (t on p-q, u on a-b) of a proper intersection, or None (parallel or apart)."""
    r, s = sub(q, p), sub(b, a)
    den = cross(r, s)
    if abs(den) < EPS:
        return None
    ap = sub(a, p)
    t, u = cross(ap, s) / den, cross(ap, r) / den
    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        return t, u
    return None


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    ab = sub(b, a)
    L2 = dot(ab, ab)
    if L2 < EPS:
        return dist(p, a)
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / L2))
    return dist(p, add(a, mul(ab, t)))


def signed_area(poly: Polygon) -> float:
    return 0.5 * sum(cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def centroid(poly: Polygon) -> Point:
    A = signed_area(poly)
    if abs(A) < EPS:
        xs, ys = zip(*poly)
        return sum(xs) / len(xs), sum(ys) / len(ys)
    cx = cy = 0.0
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
        c = x0 * y1 - x1 * y0
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    return cx / (6 * A), cy / (6 * A)


def point_in_polygon(x: float, y: float, poly: Polygon) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def is_simple(poly: Polygon) -> bool:
    """No two non-adjacent edges cross."""
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            hit = segment_intersection(a, b, c, d)
            if hit and 1e-6 < hit[0] < 1 - 1e-6 and 1e-6 < hit[1] < 1 - 1e-6:
                return False
    return True


def remove_collinear(poly: Polygon, tol_deg: float = 4.0, min_len: float = 0.3) -> Polygon:
    """Drop near-duplicate points and points on a straight run (curved streets add many)."""
    pts = [p for i, p in enumerate(poly) if dist(p, poly[i - 1]) > min_len]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            if angle_diff(heading(a, b), heading(b, c)) < math.radians(tol_deg):
                pts.pop(i)
                changed = True
                break
    return pts


def inset(poly: Polygon, distances: list[float] | float, max_miter: float = 8.0) -> Polygon | None:
    """Move every edge of a counter-clockwise polygon inwards by its distance and rejoin neighbours.
    Returns None when the result is degenerate (self-intersecting, flipped or too small)."""
    n = len(poly)
    if n < 3:
        return None
    ds = [distances] * n if isinstance(distances, (int, float)) else list(distances)
    lines = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = dist(a, b)
        if L < EPS:
            return None
        nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L        # left normal = inwards for CCW
        off = (nx * ds[i], ny * ds[i])
        lines.append((add(a, off), add(b, off)))
    out = []
    for i in range(n):
        (p0, p1), (q0, q1) = lines[i - 1], lines[i]
        r, s = sub(p1, p0), sub(q1, q0)
        den = cross(r, s)
        if abs(den) < 1e-6 * math.hypot(*r) * math.hypot(*s):   # straight on: the offset point is shared
            pt = q0
        else:
            t = cross(sub(q0, p0), s) / den
            pt = add(p0, mul(r, t))
        if dist(pt, poly[i]) > max_miter * max(ds[i - 1], ds[i], 1e-6):  # a spike at a very sharp corner
            return None
        out.append(pt)
    for i in range(n):                                  # an edge that flipped over: its neighbours overran it
        if dot(sub(out[(i + 1) % n], out[i]), sub(poly[(i + 1) % n], poly[i])) <= 0:
            return None
    if signed_area(out) <= 1.0 or not is_simple(out):
        return None
    return out


def clip_half_plane(poly: Polygon, a: Point, d: Point) -> Polygon:
    """Keep the part of poly on the left of the line through a with direction d (Sutherland-Hodgman)."""
    def side(p):
        return cross(d, sub(p, a))
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append(add(p, mul(sub(q, p), t)))
    return out


def oriented_box(poly: Polygon) -> tuple[Point, float, float, float]:
    """Minimum-area bounding rectangle over the polygon's edge directions: (centre, angle, length, width),
    with length >= width and angle the direction of the long side."""
    best = None
    for i in range(len(poly)):
        ang = heading(poly[i], poly[(i + 1) % len(poly)])
        u, v = unit(ang), unit(ang + math.pi / 2)
        us = [dot(p, u) for p in poly]
        vs = [dot(p, v) for p in poly]
        L, W = max(us) - min(us), max(vs) - min(vs)
        if best is None or L * W < best[0]:
            cu, cv = (max(us) + min(us)) / 2, (max(vs) + min(vs)) / 2
            c = add(mul(u, cu), mul(v, cv))
            best = (L * W, c, ang, L, W) if L >= W else (L * W, c, ang + math.pi / 2, W, L)
    _, c, ang, L, W = best
    return c, ang, L, W


def polyline_buffer(line: list[Point], half_width: float) -> Polygon:
    """A band of the given half width around an open polyline (for rivers)."""
    left, right = [], []
    for i, p in enumerate(line):
        a = line[max(i - 1, 0)]
        b = line[min(i + 1, len(line) - 1)]
        h = heading(a, b)
        n = unit(h + math.pi / 2)
        left.append(add(p, mul(n, half_width)))
        right.append(sub(p, mul(n, half_width)))
    return left + right[::-1]


def contains(outer: Polygon, inner: Polygon) -> bool:
    """Is polygon `inner` inside `outer` (all vertices inside, no edges crossing)?"""
    if not all(point_in_polygon(x, y, outer) for x, y in inner):
        return False
    n, m = len(inner), len(outer)
    for i in range(n):
        for j in range(m):
            hit = segment_intersection(inner[i], inner[(i + 1) % n], outer[j], outer[(j + 1) % m])
            if hit and 1e-6 < hit[0] < 1 - 1e-6 and 1e-6 < hit[1] < 1 - 1e-6:
                return False
    return True


def robust_inset(poly: Polygon, distances: list[float] | float, tries: int = 6) -> Polygon | None:
    """inset(), and if that fails, drop the vertex at the shortest edge (short kinks flip over when
    offset) and try again. The dropped edge's distance goes to the merged edge (the larger of the two)."""
    pts = list(poly)
    ds = [distances] * len(pts) if isinstance(distances, (int, float)) else list(distances)
    for _ in range(tries + 1):
        out = inset(pts, ds)
        if out is not None and contains(poly, out):
            return out                              # (dropping a vertex can cut across a notch: not allowed)
        if len(pts) <= 3:
            return None
        i = min(range(len(pts)), key=lambda k: dist(pts[k], pts[(k + 1) % len(pts)]))
        j = (i + 1) % len(pts)                      # merge edges i and j by removing vertex j
        ds[i] = max(ds[i], ds[j])
        del ds[j]
        del pts[j]
    return None
