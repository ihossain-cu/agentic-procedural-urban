"""Lots: blocks divided into plots that each face a street.

Each block's buildable land is split recursively along its oriented bounding box: across the long side
while the piece is shallow enough, and down the middle (back to back) while it is too deep for one row
of plots. Every lot keeps a FRONTAGE, the stretch of its edge on the street, so a building can face it.
Pieces with no frontage are left as back yards and courtyards.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .geom2d import (Point, Polygon, add, clip_half_plane, dist, heading, is_simple, mul, oriented_box,
                     point_in_polygon, point_segment_distance, remove_collinear, signed_area, sub, unit)


@dataclass
class Lot:
    poly: Polygon
    front: tuple[Point, Point] | None   # the frontage edge (on the street side), or None for an inner yard
    inward: Point | None                # unit normal from the frontage into the lot
    area: float
    block: int
    use: str = ""

    @property
    def frontage(self) -> float:
        return dist(*self.front) if self.front else 0.0


def _clean(poly: Polygon) -> Polygon | None:
    if len(poly) < 3:
        return None
    p = remove_collinear(poly, tol_deg=2.0, min_len=0.2)
    if len(p) < 3 or signed_area(p) < 1.0 or not is_simple(p):
        return None
    return p


def frontage(poly: Polygon, land: Polygon, tol: float = 0.05):
    """The longest edge of poly lying on the land boundary (which faces the street), with its inward normal."""
    best, best_len = None, 0.0
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = dist(a, b)
        if L <= best_len:
            continue
        m = mul(add(a, b), 0.5)
        on = any(point_segment_distance(m, land[j], land[(j + 1) % len(land)]) < tol and
                 point_segment_distance(a, land[j], land[(j + 1) % len(land)]) < tol and
                 point_segment_distance(b, land[j], land[(j + 1) % len(land)]) < tol for j in range(len(land)))
        if on:
            best, best_len = (a, b), L
    if best is None:
        return None, None
    a, b = best
    h = heading(a, b)
    return best, unit(h + math.pi / 2)          # counter-clockwise polygon: the interior is on the left


def split_lots(land: Polygon, target: float, rng: random.Random, max_depth: float = 40.0,
               jitter: float = 0.15, block: int = 0, min_frontage: float = 5.5) -> list[Lot]:
    """Divide buildable land into lots of about `target` m^2 (varying), each facing a street.
    Land deeper than about 1.6 x max_depth is first split back to back, so a block holds two rows of
    lots rather than one row of very deep ones; no split leaves a lot narrower than min_frontage."""
    pieces, done = [land], []
    guard = 0
    while pieces and guard < 2000:
        guard += 1
        p = pieces.pop()
        A = signed_area(p)
        c, ang, L, W = oriented_box(p)
        if A <= target * rng.uniform(1.25, 1.7) or L < 2 * min_frontage:
            done.append(p)
            continue
        deep = W > 1.6 * max_depth
        if deep:                                   # too deep for one row: split down the middle, back to back
            tries = [(unit(ang), unit(ang + math.pi / 2), W)]
        else:                                      # split across, keeping a street front on both pieces
            tries = [(unit(ang + math.pi / 2), unit(ang), L), (unit(ang), unit(ang + math.pi / 2), W)]
        split = None
        for d, along, size in tries:
            a = add(c, mul(along, rng.uniform(-jitter, jitter) * size))
            left = _clean(clip_half_plane(p, a, d))
            right = _clean(clip_half_plane(p, a, mul(d, -1.0)))
            if not left or not right or min(signed_area(left), signed_area(right)) < 0.3 * target:
                continue
            fl, fr = frontage(left, land)[0], frontage(right, land)[0]
            if deep or (fl and fr and min(dist(*fl), dist(*fr)) >= min_frontage):
                split = (left, right)
                break
        if split is None:
            done.append(p)
            continue
        pieces += list(split)
    lots = []
    for p in done:
        front, inward = frontage(p, land)
        lots.append(Lot(p, front, inward, signed_area(p), block))
    return lots


def fit_rect(lot: Lot, width: float, depth: float, setback: float, side_gap: float = 0.0, at: float | None = None):
    """Where a width x depth footprint goes in a lot: `setback` behind the frontage, centred on it, or
    centred `at` metres along it from its start. Returns the four corners (front-left, front-right,
    back-right, back-left) or None if it does not fit."""
    if not lot.front:
        return None
    a, b = lot.front
    if dist(a, b) < width + 2 * side_gap:
        return None
    u = unit(heading(a, b))
    n = lot.inward
    m = mul(add(a, b), 0.5) if at is None else add(a, mul(u, at))
    f = add(m, mul(n, setback))
    corners = [add(f, mul(u, -width / 2)), add(f, mul(u, width / 2)),
               add(add(f, mul(u, width / 2)), mul(n, depth)), add(add(f, mul(u, -width / 2)), mul(n, depth))]
    shrink = [add(p, mul(sub(mul(add(corners[0], corners[2]), 0.5), p), 0.02)) for p in corners]
    if all(point_in_polygon(x, y, lot.poly) for x, y in shrink):
        return corners
    return None
