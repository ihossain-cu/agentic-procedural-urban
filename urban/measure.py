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
# Terrain, calibrated on generated towns (seeds 0-11 set these; tests check seeds 12-23):
RELIEF_BAND = {"gentle": (3, 15), "moderate": (15, 32), "steep": (32, 70)}   # measured relief_m per level (seen: 8-12, 18-27, 36-49)
HILL_TOP_RANK = 0.8        # a hill town's centre must stand higher than this share of the town (seen: 0.91 or more)
HILL_SIDE_RANK = 0.55      # ...or, with the hill top off to one side, this share (seen: 0.64 or more)
HIGH_GROUND_OFF = 50       # the highest tenth of the land may lie this far (deg) from the asked direction
VALLEY_RISE = 0.5          # a valley's sides stand this share of the relief above the river (seen: 0.66; rolling up to 0.44)
SEA_MIN = 0.1              # a coastal town has at least this share of sea inside its edge (seen: 0.2 or more)
SEA_OFF = 50               # the sea may lie this far (deg) from the asked direction
STEEP_STREETS = 0.06       # share of street length over 15% grade above which streets are too steep (seen: 0.055 at most)
# Waterfronts, calibrated on coastal towns (seeds 0-11 set these; tests check seeds 12-23, every kind):
SHORE_NEAR = 20.0          # a stretch of shore is reached when a street or quay comes this close (m)
SHARE_MIN = 0.3            # a waterfront reaches at least this share of the shore in town (seen: 0.40-1.00;
                           # with none, 0.00-0.42, so the measure tells a missing waterfront only when clear)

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
        "terrain": measure_terrain(town, plan),
        **({"waterfront": wf} if (wf := measure_waterfront(town, plan)) is not None else {}),
        **({"streetscape": st["streetscape"]} if "streetscape" in st else {}),
    }


def measure_waterfront(town, plan) -> dict | None:
    """How a coastal town meets the sea; None for other towns. shore_reach_m: median distance from the
    shore inside the town edge (land cells next to the sea, the river mouth left out) to the nearest street
    edge, quay or promenade; waterfront_share: the share of that shore within SHORE_NEAR of one; kind, and
    for a harbour its basin, breakwater and jetties, from the generated town."""
    if plan.terrain is None or "sea_share_in_town" not in town.stats.get("terrain", {}):
        return None
    import numpy as np

    from .geom2d import point_in_polygon
    from .streets import WIDTH
    from .terrain import SEA

    hf, _, d_river = plan.terrain
    X, Y = hf.grid()
    land = hf.h >= SEA
    sea = ~land
    wet = np.zeros_like(land)
    wet[1:] |= sea[:-1]
    wet[:-1] |= sea[1:]
    wet[:, 1:] |= sea[:, :-1]
    wet[:, :-1] |= sea[:, 1:]
    shore = land & wet
    if d_river is not None:
        shore &= d_river > plan.settings.river_width / 2 + 20.0
    pts = np.c_[X[shore], Y[shore]]
    pts = pts[[point_in_polygon(x, y, plan.boundary) for x, y in pts]] if len(pts) else pts
    st = town.stats.get("waterfront") or {}
    out = {"kind": st.get("kind", "none")}
    if "harbour" in st:
        h = st["harbour"]
        out.update(harbour_basin_m=h["basin_m"], breakwater_m=h["breakwater_m"], jetties=h["jetties"])
    if not len(pts):
        return {**out, "shore_reach_m": None, "waterfront_share": 0.0}
    g = plan.graph
    segs, half = [], []
    for (a, b), k in sorted(g.kind.items()):
        segs.append((*g.nodes[a], *g.nodes[b]))
        half.append(WIDTH[k] / 2)
    for gr in town.ground:
        if gr["role"] in ("quay", "promenade"):
            ring = gr["points"]
            for p, q in zip(ring, ring[1:] + ring[:1]):
                segs.append((p[0], p[1], q[0], q[1]))
                half.append(0.0)
    S, H = np.array(segs, dtype=float), np.array(half)
    A, AB = S[:, :2], S[:, 2:] - S[:, :2]
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    near = np.empty(len(pts))
    for i in range(0, len(pts), 256):
        P = pts[i:i + 256, None, :]
        t = np.clip(((P - A) * AB).sum(-1) / L2, 0.0, 1.0)
        d = np.sqrt(((P - (A + t[..., None] * AB)) ** 2).sum(-1)) - H
        near[i:i + 256] = np.maximum(d.min(1), 0.0)
    return {**out, "shore_reach_m": round(float(np.median(near)), 1),
            "waterfront_share": round(float((near <= SHORE_NEAR).mean()), 2)}


def measure_terrain(town, plan) -> dict | None:
    """The ground as the critic needs it, from the natural heightfield inside the town edge; None on flat
    ground. relief_m: height range of the land (1st to 99th percentile); centre_above_mean_m: the old
    centre against the town's average; high_ground: direction of the highest tenth of the land from the
    centre; valley_rise_m: how much higher the land far from the river is than the land beside it; sea:
    direction of the sea from the centre and its share of the area inside the town edge; streets and walls
    from the generated town."""
    if plan.terrain is None:
        return None
    import numpy as np

    from .terrain import SEA, _rasterise

    hf, river, d_river = plan.terrain
    inside = _rasterise([plan.boundary], hf) > 0
    X, Y = hf.grid()
    h = hf.h
    coastal = "sea_share_in_town" in town.stats.get("terrain", {})    # only a coastal town has a sea
    land = inside & (h >= SEA) if coastal else inside
    hl = h[land]
    cx, cy = plan.centre
    R = plan.settings.radius
    out = {"relief_m": round(float(np.percentile(hl, 99) - np.percentile(hl, 1)), 1),
           "centre_above_mean_m": round(hf(cx, cy) - float(hl.mean()), 1),
           "centre_height_rank": round(float((hl < hf(cx, cy)).mean()), 2)}
    top = land & (h >= np.percentile(hl, 90))
    tx, ty = float(X[top].mean()), float(Y[top].mean())
    out["high_ground"] = direction_of(heading((cx, cy), (tx, ty))) if dist((cx, cy), (tx, ty)) > 0.15 * R else "centre"
    out["high_ground_bearing_deg"] = round(math.degrees(heading((cx, cy), (tx, ty))) % 360)
    if d_river is not None:
        near = land & (d_river < plan.settings.river_width / 2 + 40)
        far = land & (d_river > 0.45 * R)
        if near.any() and far.any():
            out["valley_rise_m"] = round(float(h[far].mean() - h[near].mean()), 1)
    sea = inside & (h < SEA) & coastal
    disc = ((X - cx) ** 2 + (Y - cy) ** 2 < (1.3 * R) ** 2) & (h < SEA) & coastal
    out["sea_share"] = round(float(sea.sum() / max(inside.sum(), 1)), 3)
    if disc.any():
        out["sea"] = direction_of(heading((cx, cy), (float(X[disc].mean()), float(Y[disc].mean()))))
        out["sea_bearing_deg"] = round(math.degrees(heading((cx, cy), (float(X[disc].mean()), float(Y[disc].mean())))) % 360)
    t = town.stats.get("terrain", {})
    for k in ("street_grade_p90", "streets_over_15pct", "wall_max_m"):
        if k in t:
            out[k] = t[k]
    return out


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
    return (notes + terrain_notes(spec, m.get("terrain")) + waterfront_notes(spec, m.get("waterfront"))
            + streetscape_notes(spec, m.get("streetscape")))


def streetscape_notes(spec: CitySpec, s: dict | None) -> list[str]:
    """Plain-language differences between the streetscape asked for and what was placed."""
    want = spec.streetscape
    if s is None:
        return []
    notes = []
    if want.square != "none" and not s.get("square_m2"):
        notes.append(f"No {want.square} square was placed: no block in the old centre has 1,200-6,500 m2 of land. "
                     f"Enlarge old_town_size or use block_size medium or large.")
    if want.furniture != "none" and s.get("lamps", 0) == 0:
        notes.append("No street lamps were placed: the streets may be too short or have no sidewalks.")
    return notes


def waterfront_notes(spec: CitySpec, w: dict | None) -> list[str]:
    """Plain-language differences between the waterfront asked for and the one generated. A coastal town
    asked for no waterfront gets no note: its shore_reach_m is in the measurements for the critic."""
    want = spec.waterfront.kind
    if want == "none" or w is None:
        return []
    name = {"promenade": "a promenade", "quay": "a quay", "harbour": "a harbour"}[want]
    if w["kind"] == "none":
        return [f"{name.capitalize()} was asked for, but no waterfront was built: the sea's edge does not run through "
                f"the town. Move terrain.coast or enlarge the radius so the shore lies inside the town."]
    notes = []
    if w["waterfront_share"] < SHARE_MIN:
        notes.append(f"{name.capitalize()} was asked for, but only {w['waterfront_share']:.0%} of the shore inside the town "
                     f"has a street or quay within {SHORE_NEAR:.0f} m (half the shore {w['shore_reach_m']:.0f} m or more away).")
    if want == "harbour" and not w.get("harbour_basin_m"):
        notes.append("A harbour was asked for, but no stretch of quay is long enough for a basin; the river mouth or the "
                     "town edge cuts the quay short.")
    return notes


def terrain_notes(spec: CitySpec, t: dict | None) -> list[str]:
    """Plain-language differences between the terrain asked for and the ground that was generated."""
    want = spec.terrain
    if want.kind == "flat":
        return [] if t is None else ["The ground is hilly although flat ground was asked for."]
    if t is None:
        return [f"The ground is flat although {want.kind.replace('_', ' ')} terrain was asked for."]
    notes = []
    lo, hi = RELIEF_BAND[want.relief]
    if not lo <= t["relief_m"] <= hi:
        level = next(k for k, (a, b) in RELIEF_BAND.items() if a <= t["relief_m"] <= b) if t["relief_m"] >= 3 else "flat"
        notes.append(f"The ground rises {t['relief_m']:.0f} m across the town, which reads as {level}, not {want.relief} "
                     f"({lo}-{hi} m).")
    if want.kind == "hill_town":
        rank = HILL_SIDE_RANK if want.high_ground else HILL_TOP_RANK
        if t["centre_height_rank"] < rank:
            notes.append(f"The old centre does not stand on the hill: it is higher than only {t['centre_height_rank']:.0%} "
                         f"of the town ({t['centre_above_mean_m']:+.0f} m against the average).")
        if want.high_ground and (t["high_ground"] == "centre" or angle_diff(
                math.radians(t["high_ground_bearing_deg"]), math.radians(BEARING[want.high_ground])) > math.radians(HIGH_GROUND_OFF)):
            notes.append(f"The high ground lies {t['high_ground']}"
                         f"{' (on the centre)' if t['high_ground'] == 'centre' else ''}, not {want.high_ground}.")
    if want.kind == "valley":
        rise = t.get("valley_rise_m")
        if rise is None or rise < VALLEY_RISE * t["relief_m"]:
            notes.append(f"The town does not read as a valley: the land away from the river stands only "
                         f"{rise or 0:.0f} m above the land beside it, with {t['relief_m']:.0f} m of relief.")
    if want.kind == "coastal":
        if t["sea_share"] < SEA_MIN or "sea" not in t:
            notes.append(f"The sea barely reaches the town ({t['sea_share']:.0%} of the area inside its edge).")
        elif angle_diff(math.radians(t["sea_bearing_deg"]), math.radians(BEARING[want.coast])) > math.radians(SEA_OFF):
            notes.append(f"The sea lies {t['sea']}, not {want.coast}.")
    if t.get("streets_over_15pct", 0) > STEEP_STREETS:
        notes.append(f"{t['streets_over_15pct']:.0%} of the street length is steeper than 15%; gentler relief, or the "
                     f"centre on lower ground, would give walkable streets.")
    return notes
