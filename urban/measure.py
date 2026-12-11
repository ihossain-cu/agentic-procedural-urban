"""Measurements of a generated town, and how it compares with the specification it was made from.

The critic agent reads these rather than guessing from a picture: the street pattern of each district
(share of right-angle junctions, typical block size), the river and its bridges, parks, density.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .geom2d import angle_diff, dist, heading, segment_intersection
from .streets import _sector_of, base_spacing
from .spec import BEARING, CitySpec, direction_of

# Calibrated on generated towns (16 seeds x 4 districts per character; see tests/test_spec_measure.py).
# Planned grids are told apart from organic districts by their share of right-angle junctions (median
# 0.72 against 0.15-0.16 since grids are laid out at once; 95th percentile of organic districts 0.25). Old towns and
# suburbs differ only a little, in block size relative to the usual street spacing (median 0.70 against
# 0.76), so for them only a clear miss is reported.
PLANNED_MIN = 0.27         # below this, a "planned grid" is not reading as one
ORGANIC_MAX = 0.30         # above this, an old town or suburb reads as a grid
SUBURB_MIN_SCALE = 0.58    # blocks smaller than this are small for a suburb
OLD_TOWN_MAX_SCALE = 0.9   # blocks larger than this are large for an old town
MIN_BLOCKS = 6             # a requested district needs this many blocks beyond the old town to be seen,
MIN_LAND_HA = 2.0          # or this much buildable land (planned grids have fewer, larger blocks)
MIN_JUNCTION_ANGLES = 12
STRAY_GRID_MIN = 0.45      # an unrequested district this regular reads clearly as a grid (a typical grid's median)

def _mid(sec) -> float:
    return sec["from"] + ((sec["to"] - sec["from"]) % (2 * math.pi)) / 2


def _right_angle_gaps(g, n):
    dirs = sorted(heading(g.nodes[n], g.nodes[m]) for m in g.adj[n])
    return [(dirs[(i + 1) % len(dirs)] - dirs[i]) % (2 * math.pi) for i in range(len(dirs))]


def measure_town(town, parts) -> dict:
    plan, blocks, use = parts["plan"], parts["blocks"], parts["use"]
    g = plan.graph
    R = plan.settings.radius
    core = plan.settings.core_radius * R
    # districts are the generator's sectors between main roads, named by the direction of their middle
    names = {}
    for i, sec in enumerate(plan.sectors):
        name = direction_of(_mid(sec))
        names[i] = name if name not in names.values() else f"{name} 2"
    index = {id(sec): i for i, sec in enumerate(plan.sectors)}

    def district(p):
        return names[index[id(_sector_of(plan.sectors, heading(plan.centre, p)))]]

    by_dir = defaultdict(lambda: {"angles": [], "land": [], "buildings": 0})
    for n in list(g.adj):
        p = g.nodes[n]
        if g.degree(n) >= 3 and core < dist(p, plan.centre) < R:
            by_dir[district(p)]["angles"] += _right_angle_gaps(g, n)
    for b in blocks:
        if b.kind == "built" and dist(b.centre, plan.centre) > core:
            v = by_dir[district(b.centre)]
            v["land"].append(b.area)
            v.setdefault("scale", []).append(math.sqrt(b.area) / base_spacing(plan, b.centre))
    districts = {}
    for d, v in by_dir.items():
        a = v["angles"]
        share = sum(abs(x - math.pi / 2) < math.radians(8) for x in a) / len(a) if a else None
        land = sorted(v["land"])
        scale = sorted(v.get("scale", []))
        sec = plan.sectors[[i for i, nm in names.items() if nm == d][0]]
        districts[d] = {"bearing_deg": round(math.degrees(_mid(sec)) % 360), "junction_angles": len(a), "right_angle_share": None if share is None else round(share, 2),
                        "median_block_m2": round(land[len(land) // 2]) if land else None, "blocks": len(land),
                        "land_ha": round(sum(land) / 10_000, 2),
                        "block_scale": round(scale[len(scale) // 2], 2) if scale else None}
    bridges = 0
    if plan.river:
        for (a, b), k in g.kind.items():
            if any(segment_intersection(g.nodes[a], g.nodes[b], r0, r1) for r0, r1 in zip(plan.river, plan.river[1:])):
                bridges += 1
    st = town.stats
    built = [b for b in blocks if b.kind == "built"]
    return {
        "radius_m": R, "main_roads": plan.stats["main_roads"], "streets_km": plan.stats["length_km"],
        "river": bool(plan.river), "bridges": bridges,
        "river_flow": direction_of(heading(plan.river[0], plan.river[-1])) if plan.river else None,
        "blocks": len(built), "parks": sum(u == "park" for u in use.values()),
        "park_share": round(sum(u == "park" for u in use.values()) / max(1, len(built)), 2),
        "buildings": st.get("buildings", 0), "plants": st.get("plants", 0), "malls": st.get("buildings mall", 0),
        "land_use": st.get("land_use", {}), "districts": districts,
    }


def character_of(d: dict) -> str | None:
    """Best guess at a district's character from its measurements (organic districts are told apart by
    block size, which is less certain than the grid test)."""
    if d.get("right_angle_share") is None or d.get("block_scale") is None:
        return None
    if d["right_angle_share"] >= ORGANIC_MAX:
        return "planned_grid"
    return "suburb" if d["block_scale"] >= 0.73 else "old_town"


def district_notes(direction: str, character: str, d: dict) -> list[str]:
    ra, sc = d["right_angle_share"], d["block_scale"]
    facts = f"{ra:.0%} right-angle junctions, blocks {sc:.2f} x the usual street spacing"
    name = character.replace("_", " ")
    if character == "planned_grid" and ra < PLANNED_MIN:
        return [f"The {direction} district was asked to be a planned grid but does not read as one ({facts}; "
                f"a grid has {PLANNED_MIN:.0%} or more). Older streets or the river may be breaking it up."]
    if character != "planned_grid" and ra >= ORGANIC_MAX:
        return [f"The {direction} district was asked to be {name} but reads as a grid ({facts})."]
    if character == "suburb" and sc < SUBURB_MIN_SCALE:
        return [f"The {direction} district has small blocks for a suburb ({facts}); larger blocks would suit it."]
    if character == "old_town" and sc > OLD_TOWN_MAX_SCALE:
        return [f"The {direction} district has large blocks for an old town ({facts})."]
    return []


def compare_to_spec(spec: CitySpec, m: dict) -> list[str]:
    """Plain-language differences between what was asked for and what was generated, largest first."""
    notes = []
    for d in spec.districts:
        # the district the generator gave this request: the one whose middle is nearest that direction
        want = math.radians(BEARING[d.direction])
        cands = [(angle_diff(math.radians(v["bearing_deg"]), want), v) for v in m["districts"].values()]
        cands = [c for c in cands if c[0] < math.radians(70)]
        got = min(cands, key=lambda c: c[0])[1] if cands else None
        if not got or got["right_angle_share"] is None or got["junction_angles"] < MIN_JUNCTION_ANGLES \
                or (got["blocks"] < MIN_BLOCKS and got.get("land_ha", 0) < MIN_LAND_HA):
            blocks, ha = (got["blocks"], got.get("land_ha", 0)) if got else (0, 0)
            notes.append(f"The {d.direction} district is too small to read as {d.character.replace('_', ' ')} "
                         f"({blocks} blocks, {ha:.1f} ha of buildable land beyond the old town). The river, the main roads or the old town may "
                         f"leave little room there: move the river, shrink old_town_size, or enlarge the radius.")
            continue
        if got["block_scale"] is not None:
            notes += district_notes(d.direction, d.character, got)
    asked = [math.radians(BEARING[d.direction]) for d in spec.districts]
    for name, v in m["districts"].items():
        mine = asked and min(angle_diff(math.radians(v["bearing_deg"]), a) for a in asked) < math.radians(35)
        if not mine and v["junction_angles"] >= 20 and (v["right_angle_share"] or 0) >= STRAY_GRID_MIN \
                and not any(d.character == "planned_grid" and angle_diff(math.radians(v["bearing_deg"]),
                            math.radians(BEARING[d.direction])) < math.radians(70) for d in spec.districts):
            notes.append(f"The {name} district reads as a grid ({v['right_angle_share']:.0%} right-angle junctions) "
                         f"although no grid was asked for there; it may draw the eye from the requested districts.")
    if spec.river.present != m["river"]:
        notes.append("A river was asked for but there is none." if spec.river.present else "There is a river but none was asked for.")
    elif spec.river.present and m["bridges"] == 0:
        notes.append("The river has no bridge: no main road crosses it.")
    if m["main_roads"] != spec.main_roads:
        notes.append(f"{m['main_roads']} main roads instead of {spec.main_roads}.")
    if spec.parks > 0 and m["parks"] == 0:
        notes.append("No park was placed; there may be no suitable mid-sized block away from the main roads.")
    if spec.shopping != "none" and m.get("malls", 0) == 0:
        notes.append("Shopping was asked for but no mall was placed; it needs large blocks (over 3,500 m^2) on the "
                     "main roads outside the old town, so try a larger radius or block_size 'large'.")
    return notes
