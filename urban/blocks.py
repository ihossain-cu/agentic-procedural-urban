"""Blocks: the land the streets enclose.

The faces of the planar street graph are found by walking around every junction; each bounded face is
a block outline along the street centrelines. Insetting it by half the street width gives the block
with its sidewalk; insetting by the sidewalk again gives the buildable land. Faces that are too small,
too thin or too sharp to build on become small plazas or green islands instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geom2d import Polygon, centroid, contains, robust_inset, segment_intersection, oriented_box, point_in_polygon, remove_collinear, signed_area
from .streets import WIDTH, StreetPlan, faces


@dataclass
class Block:
    id: int
    outline: Polygon            # along the street centrelines (counter-clockwise)
    edge_kinds: list[str]       # street kind of each outline edge
    sidewalk: Polygon | None    # outline inset by half the street width (outer edge of the sidewalk)
    land: Polygon | None        # inset again by the sidewalk: where lots and buildings go
    area: float                 # of the land (m^2), 0 if unbuildable
    kind: str = "built"         # "built", "plaza" (too small or awkward to build on), "riverside"

    @property
    def centre(self):
        return centroid(self.outline)


def find_blocks(plan: StreetPlan, sidewalk: float = 3.5, min_land: float = 250.0, min_width: float = 12.0) -> list[Block]:
    g = plan.graph
    blocks = []
    for cyc in faces(g):
        pts = [g.nodes[n] for n in cyc]
        if len(set(cyc)) < 3 or signed_area(pts) <= 0:            # the outer face (clockwise) or a spike
            continue
        if len(set(cyc)) != len(cyc):                             # touches a dangling main road: drop the spike
            cyc = _drop_spikes(cyc)
            pts = [g.nodes[n] for n in cyc]
            if len(cyc) < 3 or signed_area(pts) <= 0:
                continue
        kinds = [g.kind[g.key(a, b)] for a, b in zip(cyc, cyc[1:] + cyc[:1])]
        outline, kinds = _simplify(pts, kinds)
        half = [WIDTH[k] / 2 for k in kinds]
        side = robust_inset(outline, half)
        land = robust_inset(side, sidewalk) if side else None
        if land is not None and not contains(outline, land):
            land = None
        area = signed_area(land) if land else 0.0
        kind = "built"
        if land is None or area < min_land or oriented_box(land)[3] < min_width:
            kind, land, area = "plaza", None, 0.0
        if plan.river and _touches_river(outline, plan):
            kind, land, area = "riverside", None, 0.0          # the river runs through it: left as green banks
        blocks.append(Block(len(blocks), outline, kinds, side, land, area, kind))
    return blocks


def _touches_river(outline, plan) -> bool:
    c = centroid(outline)
    if point_in_polygon(c[0], c[1], plan.river_polygon):
        return True
    n = len(outline)
    return any(segment_intersection(outline[i], outline[(i + 1) % n], a, b)
               for i in range(n) for a, b in zip(plan.river, plan.river[1:])) and \
        any(point_in_polygon(x, y, outline) for x, y in plan.river)


def _drop_spikes(cyc: list[int]) -> list[int]:
    """Remove back-and-forth excursions (a ... x y x ...) from a face cycle."""
    out = list(cyc)
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            if out[i - 1] == out[(i + 1) % len(out)]:
                j = (i + 1) % len(out)
                for k in sorted({i, j}, reverse=True):
                    out.pop(k)
                changed = True
                break
    return out


def _simplify(pts, kinds):
    """Merge straight runs of an outline (curved streets have many short segments), keeping edge kinds."""
    keep = remove_collinear(pts)
    if len(keep) == len(pts):
        return pts, kinds
    idx = [pts.index(p) for p in keep]
    new_kinds = []
    for i, start in enumerate(idx):
        end = idx[(i + 1) % len(idx)]
        span = [(start + k) % len(pts) for k in range((end - start) % len(pts) or len(pts))]
        new_kinds.append("main" if any(kinds[s] == "main" for s in span) else "local")
    return keep, new_kinds


def block_stats(blocks: list[Block]) -> dict:
    built = [b for b in blocks if b.kind == "built"]
    areas = sorted(b.area for b in built)
    return {"blocks": len(blocks), "built": len(built), "plazas": sum(b.kind == "plaza" for b in blocks),
            "riverside": sum(b.kind == "riverside" for b in blocks),
            "median_land_m2": round(areas[len(areas) // 2]) if areas else 0,
            "land_ha": round(sum(areas) / 10_000, 1),
            "sides_median": sorted(len(b.outline) for b in built)[len(built) // 2] if built else 0}
