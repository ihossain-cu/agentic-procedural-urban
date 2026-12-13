"""A whole generated town: grown streets, blocks, land use, lots, buildings and plants, as one scene.

    python -m urban.generate --seed 3 --plan town.png         # plan view, no Blender
    python -m urban.generate --seed 3 --render                # aerial, top-down and street-level renders
    python -m urban.generate --seeds 0 1 2 3 --plan docs/     # several towns

Land use follows how towns are usually arranged: the old centre and the main roads near it carry shops
and terraces built to the street line, the rest is houses in gardens, with a few parks, plazas and green
river banks. Buildings face their street; trees line every street, fill the parks and stand in gardens.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .blocks import Block, find_blocks
from .designs import catalog
from .geom2d import (Polygon, add, centroid, dist, heading, mul, point_in_polygon, polyline_buffer, segment_intersection,
                     signed_area, unit)
from .lots import Lot, fit_rect, split_lots
from .materials import design_finish, instance_variation, texture_ground, texture_terrain
from .meshes import building_mesh, plant_meshes
from .streets import WIDTH, StreetPlan, StreetSettings, grow_streets
from .terrain import BLOCK_FLAT, FLOODPLAIN, SEA, TerrainSettings, TownGround
from .town import Town
from .vegetation import MAX_PLANT_SLOPE, habitat_weights, keys_by_species, pick, poisson_disk, scatter

COLORS = {"marking": "#e8e4d8", "country": "#9fb57f", "water": "#6f9fc4", "street": "#55575a", "main": "#4a4c50",
          "sidewalk": "#b8b2a6", "bank": "#8fae6a", "paving": "#c9bfa8", "yard": "#93a96e",
          "lawn": "#6f9a4f", "court": "#a7a58a", "parking": "#7d7f80", "square": "#d3c5a5"}
# ground layers, bottom to top, far enough apart not to flicker in distant views: the green bank, the
# river over it, streets and bridges over the river, then sidewalks a kerb's height above the street and
# the land behind them
Z = {"country": 0.0, "bank": 0.05, "water": 0.10, "local": 0.15, "main": 0.18, "sidewalk": 0.25, "land": 0.30,
     "parking": 0.34, "stall": 0.38}

PARKING_DEPTH = 18.0   # street edge to shop fronts: stalls 5 m, aisle 6 m, stalls 5 m, walk 2 m

USES = {  # lot size (m^2), lot depth and frontage (m), building kinds, setback and side gap (m)
    "centre": dict(target=260, depth=26, frontage=5.5, kinds=("rowhouse", "commercial"), setback=0.3, gap=0.0),
    "mixed": dict(target=420, depth=30, frontage=8.0, kinds=("commercial", "rowhouse"), setback=0.5, gap=0.0),
    "residential": dict(target=480, depth=28, frontage=12.0, kinds=("house",), setback=4.0, gap=1.5),
    # shopping: a strip mall or plaza behind a parking forecourt (two rows of stalls and an aisle)
    "retail": dict(target=3600, depth=75, frontage=40.0, kinds=("mall",), setback=PARKING_DEPTH, gap=3.0),
}


@dataclass
class TownSpec:
    streets: StreetSettings = field(default_factory=StreetSettings)
    designs: dict = field(default_factory=lambda: {"house": 14, "rowhouse": 8, "commercial": 8, "civic": 3})
    park_share: float = 0.08                  # of built blocks
    plant_varieties: int = 3
    plant_detail: str = "lowpoly"             # "full" for high-detail plants (about 8x the faces)
    street_species: tuple[str, ...] = ("maple", "oak", "birch", "poplar")
    main_species: str = "oak"
    park_mix: dict = field(default_factory=lambda: {"oak": 3, "maple": 3, "birch": 2, "pine": 2, "willow": 1})
    bank_mix: dict = field(default_factory=lambda: {"willow": 3, "poplar": 2, "birch": 1})
    garden_mix: dict = field(default_factory=lambda: {"shrub": 3, "birch": 1, "maple": 1, "pine": 1})
    park_shrubs: dict = field(default_factory=lambda: {"shrub": 1})
    wood_mix: dict | None = None              # woodland species; None: WOOD_MIX
    plant_season: str | None = None           # spring, summer, autumn, winter (flora >= 0.7); None: as before
    tree_spacing: float = 12.0
    retail_share: float = 0.04                # of built blocks, given to strip malls and shopping plazas
    terrain: TerrainSettings | None = None    # None: flat ground, exactly as before terrain existed
    materials: dict | None = None             # {"style", "weathering"} (urban.materials); None: flat colours
    waterfront: object = None                 # urban.waterfront.WaterfrontSettings (coastal only); None: none
    bridges: str | None = None                # "beam" or "arch" (urban.bridges); None: plain, as before
    streetscape: dict | None = None           # {"furniture", "boundaries", "square"} (urban.furniture); None: none
    seed: int = 0


def land_use(plan: StreetPlan, blocks: list[Block], spec: TownSpec, rng: random.Random) -> dict[int, str]:
    R = plan.settings.radius
    core = plan.settings.core_radius * R
    use = {}
    built = [b for b in blocks if b.kind == "built"]
    for b in built:
        r = dist(b.centre, plan.centre)
        on_main = "main" in b.edge_kinds
        if r < core * 1.05:
            use[b.id] = "centre"
        elif on_main and r < 0.6 * R:
            use[b.id] = "mixed"
        else:
            use[b.id] = "residential"
    # parks: mid-sized blocks between the centre and the edge, off the main roads, spread out
    cands = sorted((b for b in built if 0.15 * R < dist(b.centre, plan.centre) < 0.75 * R and "main" not in b.edge_kinds
                    and 1500 < b.area < 9000), key=lambda b: rng.random())
    chosen = []
    for b in cands:
        if len(chosen) >= max(1, round(spec.park_share * len(built))):
            break
        if all(dist(b.centre, c.centre) > 0.3 * R for c in chosen):
            chosen.append(b)
            use[b.id] = "park"
    if spec.retail_share > 0:
        _retail(plan, built, use, spec)
    for b in blocks:
        if b.kind != "built":
            use[b.id] = b.kind                     # plaza, riverside
    return use


def _retail(plan: StreetPlan, built: list[Block], use: dict[int, str], spec: TownSpec) -> None:
    """Large blocks on the main roads, outside the old centre, become shopping: strip malls and plazas.
    Uses its own random numbers, so the rest of the town is laid out as it would be without them."""
    R = plan.settings.radius
    rng = random.Random(spec.seed + 211)
    cands = [b for b in built if use[b.id] in ("mixed", "residential") and b.area > 3500
             and 0.3 * R < dist(b.centre, plan.centre) < 0.95 * R]
    cands.sort(key=lambda b: ("main" not in b.edge_kinds, -b.area, rng.random()))
    chosen: list[Block] = []
    for b in cands:
        if len(chosen) >= max(1, round(spec.retail_share * len(built))):
            break
        if all(dist(b.centre, c.centre) > 0.25 * R for c in chosen):
            chosen.append(b)
            use[b.id] = "retail"


def _rect_bounds(corners):
    xs, ys = zip(*corners)
    return min(xs), max(xs), min(ys), max(ys)


def _pose(lot: Lot, key: str, local: dict, corners, setback: float):
    """Placement that puts the design's front face on the front edge of `corners`, facing the street."""
    x0, x1, y0, y1 = local[key]
    n = lot.inward
    rot = math.degrees(math.atan2(n[1], n[0])) - 90.0          # local +y (the back) points into the lot
    th = math.radians(rot)
    ux, uy = math.cos(th), math.sin(th)                        # local +x in the world
    front_mid = mul(add(corners[0], corners[1]), 0.5)
    cx = (x0 + x1) / 2
    ox = front_mid[0] - (ux * cx - uy * y0)
    oy = front_mid[1] - (uy * cx + ux * y0)
    return {"x": round(ox, 2), "y": round(oy, 2), "rotation_deg": round(rot, 1)}


def place_terrace(lot: Lot, use: str, designs: dict, local: dict, rng: random.Random) -> list:
    """Town-centre frontage: buildings side by side along the whole street edge, no gaps, as in a terrace
    or a high street. Each picks a design that fits the space left."""
    rules = USES[use]
    if not lot.front:
        return []
    L = lot.frontage
    options = [k for k in designs if k.rsplit("_", 1)[0] in rules["kinds"]]
    out, pos = [], 0.3
    while pos < L - 5.0:
        rng.shuffle(options)
        placed = False
        for key in options:
            x0, x1, y0, y1 = local[key]
            w, d = x1 - x0, y1 - y0
            if pos + w > L - 0.3:
                continue
            corners = fit_rect(lot, w, d, rules["setback"], at=pos + w / 2)
            if corners is None:
                continue
            out.append((key, _pose(lot, key, local, corners, rules["setback"]), corners))
            pos += w + 0.05
            placed = True
            break
        if not placed:
            pos += 3.0                     # a passage or yard entrance, then try again
    return out


def place_building(lot: Lot, use: str, designs: dict, local: dict, rng: random.Random):
    """The largest design of a suitable kind that fits the lot, facing its street."""
    rules = USES[use]
    if not lot.front:
        return None
    big = lot.area > 1400 and use in ("centre", "mixed") and rng.random() < 0.5
    kinds = ("civic",) + rules["kinds"] if big else rules["kinds"]
    options = [k for k in designs if k.rsplit("_", 1)[0] in kinds]
    rng.shuffle(options)
    options.sort(key=lambda k: -(local[k][1] - local[k][0]) * (local[k][3] - local[k][2]))
    for key in options[:12]:
        x0, x1, y0, y1 = local[key]
        w, d = x1 - x0, y1 - y0
        corners = fit_rect(lot, w, d, rules["setback"], rules["gap"])
        if corners is None:
            continue
        return key, _pose(lot, key, local, corners, rules["setback"]), corners
    return None


def make_generated_town(spec: TownSpec | None = None, plants: dict[str, dict] | None = None) -> tuple[Town, dict]:
    spec = spec or TownSpec()
    st = spec.streets
    if st.seed != spec.seed:
        st = StreetSettings(**{**st.__dict__, "seed": spec.seed})
    rng = random.Random(spec.seed + 101)
    if spec.waterfront is not None:
        plan = grow_streets(st, spec.terrain, spec.seed, waterfront=spec.waterfront)
    elif spec.terrain is None:
        plan = grow_streets(st)
    else:
        plan = grow_streets(st, spec.terrain, spec.seed)
    blocks = find_blocks(plan)
    use = land_use(plan, blocks, spec, rng)
    sc = _streetscape(spec)
    square = _square_block(plan, blocks, use) if sc["square"] != "none" else None
    if square is not None:
        use[square.id] = "square"

    species = set(spec.street_species) | {spec.main_species} | set(spec.park_mix) | set(spec.bank_mix) | set(spec.garden_mix)
    species |= set(spec.park_shrubs)
    if spec.terrain is not None and spec.terrain.woodland > 0:
        species |= set(spec.wood_mix or WOOD_MIX)
    catalog_args = {"species": {s: spec.plant_varieties for s in sorted(species)}, "seed": spec.seed}
    if spec.materials:
        catalog_args["textured"] = True
    if spec.plant_season:
        catalog_args["season"] = spec.plant_season
    raw_plants = plants if plants is not None else plant_meshes(**catalog_args, detail=spec.plant_detail)
    keys = keys_by_species(raw_plants)
    counts = dict(spec.designs)
    if spec.retail_share > 0:
        counts.setdefault("mall", 6)          # appended last, so the other designs are drawn as before
    designs = catalog(random.Random(spec.seed + 7), counts)
    if spec.materials:
        designs = _with_finishes(designs, spec.materials, random.Random(spec.seed + 13))
    bmeshes = {k: building_mesh(s) for k, s in designs.items()}
    local = {k: tuple(m["bbox"][:4]) for k, m in bmeshes.items()}

    instances, outlines, footprints = [], [], []
    tg = _fit_streets(plan, spec) if spec.terrain is not None else None
    ground = (_ground(plan, blocks, use) if tg is None
              else _ground_on_terrain(plan, blocks, use, tg, spec.terrain.kind == "coastal"))
    quay = _quay(plan, tg, ground) if plan.waterfront is not None else []
    site, slope_at = _habitat(tg, spec) if tg is not None else (None, None)
    # by the water the bank trees, on the drier valley sides away from it the woodland species as well
    wood = spec.wood_mix or WOOD_MIX
    # only species in the catalog: without woodland the wood species are not loaded, and a planting palette's
    # wood mix may name species its other mixes do not (flowering, mediterranean), so those are left out here
    BANK_AND_WOOD = {k: spec.bank_mix.get(k, 0) * 3 + wood.get(k, 0) for k in {**spec.bank_mix, **wood} if k in keys}
    groups: Counter = Counter()
    all_lots: list[Lot] = []
    frontages, park_sites = [], []               # for furniture and boundaries, after the layout

    for b in blocks:
        u = use[b.id]
        if u in USES and b.land:
            r = USES[u]
            lots = split_lots(b.land, r["target"] * rng.uniform(0.85, 1.2), rng, max_depth=r["depth"],
                              min_frontage=r["frontage"], block=b.id)
            lot_z = _lot_heights(lots, tg) if tg is not None else {}
            for lot in lots:
                lot.use = u
                all_lots.append(lot)
                z = lot_z.get(id(lot))
                if z is not None:
                    ground.append(_poly3(lot.poly, [z] * len(lot.poly), _LAND.get(u, COLORS["yard"]), Z["land"], u, tg))
                    tg.add_terrace(lot.poly, lambda p, z=z: z, b.id, Z["land"])
                if u in ("centre", "mixed") and not (lot.area > 1400 and rng.random() < 0.4):
                    row = place_terrace(lot, u, designs, local, rng)
                else:
                    one = place_building(lot, u, designs, local, rng)
                    row = [one] if one else []
                if u == "retail":
                    for key, pl, corners in row:
                        ground += _parking(corners, lot.inward, z)
                        groups["parking forecourts"] += 1
                for key, pl, corners in row:
                    if z is not None:
                        pl["z"] = round(z, 2)
                    instances.append((key, pl))
                    outlines.append((key, corners))
                    footprints.append((key, _rect_bounds(corners)))
                    groups["buildings"] += 1
                    groups[f"buildings {key.rsplit('_', 1)[0]}"] += 1
                    if u == "residential":                    # a tree or shrubs in the garden
                        frontages.append((lot, corners, z))
                        garden = scatter(lot.poly, spec.garden_mix, keys, rng, 5.0, avoid=[_rect_bounds(corners)],
                                         margin=2.0, scale=(0.5, 0.75), max_points=2, site=site)
                        instances += garden
                        groups["garden plants"] += len(garden)
                if not row:
                    groups["empty lots"] += 1
        elif u == "park" and b.land:
            trees = scatter(b.land, spec.park_mix, keys, rng, 9.0, margin=0.0, site=site)
            near = [(p["x"] - 2.5, p["x"] + 2.5, p["y"] - 2.5, p["y"] + 2.5) for _, p in trees]
            shrubs = scatter(b.land, spec.park_shrubs, keys, rng, 4.0, avoid=near, margin=1.0, scale=(0.7, 1.2),
                             max_points=int(math.sqrt(b.area)))
            if tg is not None:
                _park(b, tg, ground)
            park_sites.append((b, [(p["x"], p["y"]) for _, p in trees + shrubs]))
            instances += trees + shrubs
            groups["park trees"] += len(trees)
            groups["park shrubs"] += len(shrubs)
        elif u == "square" and b.land and tg is not None:
            _park(b, tg, ground, role="square", color=COLORS["square"])
        elif u == "riverside" and b.sidewalk:
            pts = [p for p in poisson_disk(b.sidewalk, 10.0, rng)
                   if not point_in_polygon(p[0], p[1], _wide_river(plan))]
            if slope_at is not None:                       # no trees on the steepest valley sides
                pts = [p for p in pts if slope_at(*p) <= MAX_PLANT_SLOPE]
            for x, y in pts:
                sp = _pick(rng, spec.bank_mix) if site is None else pick(rng, site(x, y, BANK_AND_WOOD))
                instances.append((rng.choice(keys[sp]), {"x": round(x, 2), "y": round(y, 2),
                                  "rotation_deg": round(rng.uniform(-180, 180), 1), "scale": round(rng.uniform(0.8, 1.05), 3)}))
            groups["riverbank trees"] += len(pts)

    trees = _street_trees(plan, blocks, spec, keys, rng)
    instances += trees
    groups["street trees"] = len(trees)
    if tg is not None and spec.terrain.woodland > 0:
        wood = _woodland(plan, tg, spec, keys, site, slope_at)
        instances += wood
        groups["woodland trees"] = len(wood)
    fmeshes, furniture, bounds, sstats = {}, [], None, None
    if sc != NO_STREETSCAPE:
        fmeshes, furniture, bounds, sstats = _furnish(plan, blocks, use, spec, sc, keys, square, frontages,
                                                     park_sites, quay, tg, instances)
        instances += furniture

    if spec.materials:                                # after every rng draw above, so the layout is unchanged
        vrng = random.Random(spec.seed + 17)
        for _, p in instances:
            p.update(instance_variation(vrng))
    meshes = {**bmeshes, **raw_plants, **fmeshes}
    used = {k for k, _ in instances}
    xs, ys = zip(*plan.boundary)
    pad = 60.0
    extent = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)
    plants_in_scene = [k for k, _ in instances if k in raw_plants]
    if sstats is not None:
        groups["furniture"] = len(furniture)
    stats = {
        **plan.stats, "blocks": len(blocks), "land_use": dict(Counter(use.values())), "lots": len(all_lots),
        **dict(groups), "plants": len(plants_in_scene), "instances": len(instances),
        "building_designs": len({k for k in used if k in designs}), "plant_varieties": len({k for k in used if k in raw_plants}),
        "faces_in_scene": sum(len(meshes[k]["faces"]) for k, _ in instances),
        "extent_m": [round(extent[1] - extent[0]), round(extent[3] - extent[2])],
    }
    cameras = _cameras(plan)
    terrain_meshes, hf = [], None
    bridge = _bridges(plan, spec, tg) if spec.bridges in ("beam", "arch") else None
    if tg is not None:
        plants_on = [p for k, p in instances if k not in designs and k not in fmeshes]
        terrain_meshes, hf, tstats = _finish_terrain(tg, plan, ground, plants_on, cameras, spec.terrain.kind == "coastal")
        if furniture:
            _stand_on(ground, FURNITURE_STANDING, [p for _, p in furniture], hf, layer=True)
        stats["terrain"] = tstats
        if plan.waterfront is not None:
            stats["waterfront"] = _finish_waterfront(plan, tg, quay, terrain_meshes, hf)
    if bridge is not None:
        mesh, count = bridge
        if mesh is not None:
            terrain_meshes.append(mesh)
        stats["bridges"] = {"style": spec.bridges, "count": count, "faces": len(mesh["faces"]) if mesh else 0}
    if sstats is not None:
        if tg is None:
            _stand_on(ground, FURNITURE_STANDING, [p for _, p in furniture], None, layer=True)
        if bounds is not None:
            terrain_meshes.append(bounds)
        sstats["faces"] = sum(len(fmeshes[k]["faces"]) for k, _ in furniture if k in fmeshes) + (len(bounds["faces"]) if bounds else 0)
        stats["streetscape"] = sstats
    if tg is not None:
        stats["faces_terrain"] = sum(len(m["faces"]) for m in terrain_meshes)
    if spec.materials:
        texture_ground(ground, spec.materials["weathering"])
        texture_terrain(terrain_meshes, spec.materials["weathering"])
        texture_terrain(list(fmeshes.values()), spec.materials["weathering"])
        stats["materials"] = dict(spec.materials)
    town = Town(meshes, designs, instances, ground, footprints, extent, cameras, stats, outlines,
                terrain=terrain_meshes, heightfield=hf)
    town.plant_catalog = catalog_args if plants is None else None    # stand-in plants cannot be rebuilt
    return town, {"plan": plan, "blocks": blocks, "use": use, "lots": all_lots, "town_ground": tg}


def _with_finishes(designs: dict, materials: dict, rng: random.Random) -> dict:
    """Every building design with a pba finish chosen for its kind and the town's style."""
    from pba.spec import BuildingSpec

    out = {}
    for key, s in designs.items():
        f = design_finish(key.rsplit("_", 1)[0], materials["style"], materials["weathering"], rng)
        out[key] = BuildingSpec.model_validate({**s.model_dump(mode="json"), "finish": f})
    return out


def with_plant_detail(town: Town, detail: str) -> Town:
    """The same town with its plants rebuilt at another level of detail: same species, varieties,
    positions and sizes, only the meshes change. Used to render or export a town in high detail after
    planning it in low detail."""
    from dataclasses import replace

    cat = getattr(town, "plant_catalog", None)
    if not cat:
        raise ValueError("this town has no plant catalogue to rebuild (made with stand-in plants?)")
    plants = plant_meshes(**cat, detail=detail)
    meshes = {k: (plants[k] if k in plants else m) for k, m in town.meshes.items()}
    out = replace(town, meshes=meshes, stats={**town.stats, "plant_detail": detail,
                                              "faces_in_scene": sum(len(meshes[k]["faces"]) for k, _ in town.instances)})
    out.plant_catalog = cat
    return out


def _pick(rng, weights):
    total = sum(weights.values())
    r = rng.uniform(0, total)
    for k, w in weights.items():
        r -= w
        if r <= 0:
            return k
    return k


def _wide_river(plan):
    if not hasattr(plan, "_wide_river"):
        plan._wide_river = polyline_buffer(plan.river, plan.settings.river_width / 2 + 3.0) if plan.river else []
    return plan._wide_river


def _street_trees(plan: StreetPlan, blocks: list[Block], spec: TownSpec, keys, rng) -> list:
    """Trees on both sidewalks of every street, clear of junctions, bridges and lot entrances."""
    g = plan.graph
    rings = [(b.sidewalk, b.land) for b in blocks if b.sidewalk and b.kind in ("built", "plaza")]
    river = _wide_river(plan)
    out = []
    sectors = plan.sectors
    for (a, b), kind in g.kind.items():
        p, q = g.nodes[a], g.nodes[b]
        L = dist(p, q)
        gap = 9.0
        if L < 2 * gap + 4:
            continue
        if kind == "main":
            sp = spec.main_species
        else:
            ang = heading(plan.centre, mul(add(p, q), 0.5))
            idx = min(range(len(sectors)), key=lambda i: abs(((ang - sectors[i]["from"]) % (2 * math.pi))))
            sp = spec.street_species[idx % len(spec.street_species)]
        u = unit(heading(p, q))
        n = (-u[1], u[0])
        off = WIDTH[kind] / 2 + 1.3
        count = int((L - 2 * gap) // spec.tree_spacing) + 1
        start = gap + (L - 2 * gap - (count - 1) * spec.tree_spacing) / 2
        for side in (1, -1):
            for k in range(count):
                t = start + k * spec.tree_spacing
                x, y = p[0] + u[0] * t + n[0] * off * side, p[1] + u[1] * t + n[1] * off * side
                if river and point_in_polygon(x, y, river):
                    continue
                if not any(point_in_polygon(x, y, s) and not (l and point_in_polygon(x, y, l)) for s, l in rings):
                    continue
                out.append((rng.choice(keys[sp]), {"x": round(x, 2), "y": round(y, 2),
                            "rotation_deg": round(rng.uniform(-180, 180), 1), "scale": round(rng.uniform(0.5, 0.65), 3)}))
    return out


def _parking(corners, inward, z: float | None = None) -> list[dict]:
    """A paved forecourt between the street and a mall's front, with two rows of stalls marked on it.
    On terrain (z given) it lies on the lot's terrace."""
    if z is not None:
        out = _parking(corners, inward)
        for poly in out:
            poly["points"] = [[p[0], p[1], round(z, 3)] for p in poly["points"]]
        return out
    c0, c1 = corners[0], corners[1]                   # the building's front edge (left, right)
    out_n = mul(inward, -1)                           # from the building towards the street
    depth = PARKING_DEPTH - 0.5
    pave = [c0, c1, add(c1, mul(out_n, depth)), add(c0, mul(out_n, depth))]
    out = [{"points": pave, "color": COLORS["parking"], "z": Z["parking"], "role": "parking"}]
    u = unit(heading(c0, c1))
    w = dist(c0, c1)
    for row_start in (2.0, 13.0):                     # metres out from the shop fronts: stalls 5 m long
        k = 1.5
        while k < w - 1.5:
            p = add(add(c0, mul(u, k)), mul(out_n, row_start))
            q = add(p, mul(out_n, 5.0))
            h = mul(u, 0.06)
            out.append({"points": [add(p, mul(h, -1)), add(p, h), add(q, h), add(q, mul(h, -1))],
                        "color": COLORS["marking"], "z": Z["stall"], "role": "stall"})
            k += 2.6
    return out


def _ground(plan: StreetPlan, blocks: list[Block], use: dict) -> list[dict]:
    xs, ys = zip(*plan.boundary)
    pad = 300.0
    country = [(min(xs) - pad, min(ys) - pad), (max(xs) + pad, min(ys) - pad), (max(xs) + pad, max(ys) + pad), (min(xs) - pad, max(ys) + pad)]
    out = [{"points": country, "color": COLORS["country"], "z": Z["country"], "role": "country"}]
    if plan.river_polygon:
        out.append({"points": plan.river_polygon, "color": COLORS["water"], "z": Z["water"], "role": "water"})
    g = plan.graph
    for (a, b), kind in g.kind.items():
        p, q = g.nodes[a], g.nodes[b]
        u = unit(heading(p, q))
        n = mul((-u[1], u[0]), WIDTH[kind] / 2)
        quad = [add(p, mul(n, -1)), add(q, mul(n, -1)), add(q, n), add(p, n)]
        out.append({"points": quad, "color": COLORS["main" if kind == "main" else "street"], "z": Z[kind], "role": kind})
    for (a, b), kind in g.kind.items():                 # dashed centre lines, clear of the junctions
        p, q = g.nodes[a], g.nodes[b]
        L = dist(p, q)
        u = unit(heading(p, q))
        w = mul((-u[1], u[0]), 0.08)
        t = WIDTH[kind] / 2 + 3.0
        while t + 3.0 < L - WIDTH[kind] / 2 - 3.0:
            s0, s1 = add(p, mul(u, t)), add(p, mul(u, t + 3.0))
            out.append({"points": [add(s0, mul(w, -1)), add(s1, mul(w, -1)), add(s1, w), add(s0, w)],
                        "color": COLORS["marking"], "z": Z[kind] + 0.025, "role": "marking"})
            t += 9.0
    for v, nbrs in g.adj.items():
        if len(nbrs) < 2:
            continue
        kinds = [g.kind[g.key(v, w)] for w in nbrs]
        r = max(WIDTH[k] for k in kinds) / 2
        k = "main" if "main" in kinds else "local"
        c = g.nodes[v]
        out.append({"points": [add(c, mul(unit(2 * math.pi * i / 10), r)) for i in range(10)],
                    "color": COLORS["main" if k == "main" else "street"], "z": Z[k] + 0.01, "role": k})
    for b in blocks:
        u = use[b.id]
        if b.sidewalk:
            col = COLORS["bank"] if u == "riverside" else COLORS["paving"] if u == "plaza" else COLORS["sidewalk"]
            bank = u == "riverside"
            out.append({"points": b.sidewalk, "color": col, "z": Z["bank" if bank else "sidewalk"],
                        "role": "bank" if bank else "sidewalk"})
        if b.land:
            col = {"park": COLORS["lawn"], "centre": COLORS["court"], "mixed": COLORS["court"],
                   "retail": COLORS["court"], "square": COLORS["square"]}.get(u, COLORS["yard"])
            out.append({"points": b.land, "color": col, "z": Z["land"], "role": u})
    return out


# ---------------------------------------------------------------- streetscape (only when TownSpec.streetscape is set)

NO_STREETSCAPE = {"furniture": "none", "boundaries": "none", "square": "none"}
SQUARE_TREES = ("maple", "oak")         # species round the main square, when the town has them


def _streetscape(spec: TownSpec) -> dict:
    return {**NO_STREETSCAPE, **(spec.streetscape or {})}


def _square_block(plan: StreetPlan, blocks: list[Block], use: dict) -> Block | None:
    """The old-centre block nearest the town centre with room for a square (a mixed block if the centre
    has none)."""
    from .furniture import SQUARE_AREA

    for kinds in (("centre",), ("mixed",)):
        cands = [b for b in blocks if use.get(b.id) in kinds and b.land and SQUARE_AREA[0] <= b.area <= SQUARE_AREA[1]]
        if cands:
            return min(cands, key=lambda b: (dist(b.centre, plan.centre), b.id))
    return None


def _furnish(plan: StreetPlan, blocks: list[Block], use: dict, spec: TownSpec, sc: dict, keys, square,
             frontages, park_sites, quay, tg, instances) -> tuple:
    """Street furniture, the square's contents and the boundaries mesh: (meshes, instances, mesh or None,
    stats). Uses its own random numbers."""
    from . import furniture as F
    from .terrain import plane_fit

    rng = random.Random(spec.seed + 307)
    meshes = F.furniture_meshes()
    out: list = []
    plant_keys = {k for ks in keys.values() for k in ks}
    trees = [(p["x"], p["y"]) for k, p in instances if k in plant_keys]
    st = plan.settings
    core = st.core_radius * st.radius
    level = sc["furniture"]
    stats: dict = {"furniture": level, "boundaries": sc["boundaries"], "square": sc["square"]}

    if square is not None:                                  # the main square
        species = [s for s in SQUARE_TREES if s in keys] or sorted(keys)[:1]
        lay = F.square_layout(square.land, sc["square"], [k for s in species for k in keys[s]], rng)
        out += lay["items"] + lay["trees"]
        stats["square_m2"] = round(square.area)
        stats["square_trees"] = len(lay["trees"])
        if level == "full":                                 # bollards along the square's edges
            near = [(p["x"], p["y"]) for _, p in lay["items"] + lay["trees"]]
            for a, b in zip(square.land, square.land[1:] + square.land[:1]):
                L = dist(a, b)
                n_in = F._inward(square.land, a, b)
                u = unit(heading(a, b))
                k = 4.0
                while k < L - 3.0:
                    p = add(add(a, mul(u, k)), mul(n_in, 0.5))
                    if not F._near(p, near, 2.0):
                        out.append(F.place("bollard", p))
                    k += 4.0
        trees += [(p["x"], p["y"]) for _, p in lay["trees"]]
    elif sc["square"] != "none":
        stats["square_m2"] = 0

    if level != "none":
        rings = [(b.sidewalk, b.land) for b in blocks if b.sidewalk and b.kind in ("built", "plaza")]
        river = _wide_river(plan)

        def on_sidewalk(p):
            return any(point_in_polygon(p[0], p[1], s) and not (l and point_in_polygon(p[0], p[1], l)) for s, l in rings)

        lamps = F.street_lamps(plan.graph, WIDTH.__getitem__, on_sidewalk,
                               lambda p: bool(river) and point_in_polygon(p[0], p[1], river),
                               lambda p: plan.regularity_at(p) < 0.3 and dist(p, plan.centre) < 0.75 * st.radius,
                               level, lambda p: dist(p, plan.centre) < core * 1.05, rng, tree_spacing=spec.tree_spacing)
        out += [l for l in lamps if not F._near((l[1]["x"], l[1]["y"]), trees, F.CLEAR_OF_TREES)]
    if level == "full":
        for b, near in park_sites:
            out += F.edge_benches(b.land, F.BENCH_SPACING["park"], F.BENCH_INSET, near)
        if quay and plan.waterfront is not None:            # benches on the promenade or quay, facing the sea
            wf = plan.waterfront
            run = F.BENCH_SPACING["shore"] / 2
            for i, (k, quad, zs) in enumerate(quay):
                run += dist(wf.edge[k], wf.edge[min(k + 1, len(wf.edge) - 1)])
                if run < F.BENCH_SPACING["shore"]:
                    continue
                run = 0.0
                c = (sum(p[0] for p in quad) / 4, sum(p[1] for p in quad) / 4)
                n = wf.inland[k]
                out.append(F.place("bench", c, F.facing((-n[0], -n[1]))))
        for b in blocks:                                    # leftover plazas: a tree and two benches
            if use[b.id] != "plaza" or not b.sidewalk or abs(signed_area(b.sidewalk)) < 700:
                continue
            c, r = F.pole_of(b.sidewalk)
            if r < 6.0 or F._near(c, trees, 4.0):
                continue
            sp = SQUARE_TREES[0] if SQUARE_TREES[0] in keys else sorted(keys)[0]
            out.append((rng.choice(keys[sp]), {"x": round(c[0], 2), "y": round(c[1], 2),
                        "rotation_deg": round(rng.uniform(-180, 180), 1), "scale": round(rng.uniform(0.55, 0.7), 3)}))
            ang = rng.uniform(0, math.pi)
            for s in (1, -1):
                d = unit(ang + (0 if s > 0 else math.pi))
                out.append(F.place("bench", add(c, mul(d, 2.8)), F.facing(mul(d, -1))))
            stats["plazas_dressed"] = stats.get("plazas_dressed", 0) + 1

    bounds = None
    if sc["boundaries"] != "none":
        B = F.Boundaries()
        brng = random.Random(spec.seed + 311)
        plant_hedges = sc.get("hedges", "box") == "plant"
        hedge_m = 0.0
        for lot, corners, z in frontages:
            kind = F.boundary_kind(sc["boundaries"], plan.regularity_at(lot.front[0]), brng)
            door = mul(add(corners[0], corners[1]), 0.5)
            z0 = (z if z is not None else 0.0) + Z["land"]
            for a, b in F.front_runs(lot.front, lot.inward, door):
                if kind == "hedge" and plant_hedges:      # flora hedges, instanced along the run
                    out += F.hedge_pieces(a, b)
                    hedge_m += dist(a, b)
                else:
                    B.run(kind, a, b, z0)
        if plant_hedges and hedge_m > 0:
            from .meshes import hedge_meshes
            meshes.update(hedge_meshes(F.HEDGE[0], F.HEDGE[1], seed=spec.seed, detail=spec.plant_detail,
                                       textured=bool(spec.materials), season=spec.plant_season))
            stats["plant_hedge_m"] = round(hedge_m)
        for b, _ in park_sites:
            if tg is None:
                plane = lambda p: Z["land"]
            else:
                pa, pb, pc = plane_fit([(p[0], p[1], tg.street_z(p)) for p in b.land])
                plane = lambda p, pa=pa, pb=pb, pc=pc: pa * p[0] + pb * p[1] + pc + Z["land"]
            for a, c in F.ring_runs(b.land, 0.3):
                B.run("railing", a, c, plane(a), plane(c))
        bounds = B.mesh()
        stats["boundary_m"] = {k: round(v) for k, v in B.length.items() if v > 0}

    counts = Counter(k.split("_")[0] if not k.startswith("lamp") else k for k, _ in out if k in meshes)
    if counts.get("hedge"):
        stats["hedge_pieces"] = counts["hedge"]
    stats.update({"lamps": counts.get("lamp_lantern", 0) + counts.get("lamp_pole", 0),
                  "lanterns": counts.get("lamp_lantern", 0), "benches": counts.get("bench", 0),
                  "bollards": counts.get("bollard", 0), "stalls": counts.get("stall", 0),
                  "centrepiece": next((k for k, _ in out if k in ("fountain", "monument")), None)})
    return meshes, out, bounds, stats


# ---------------------------------------------------------------- terrain (only when TownSpec.terrain is set)

_LAND = {"park": COLORS["lawn"], "centre": COLORS["court"], "mixed": COLORS["court"], "retail": COLORS["court"]}


def _fit_streets(plan: StreetPlan, spec: TownSpec) -> TownGround:
    """Natural ground, river valley and graded junctions."""
    from .terrain import country_extent, natural_terrain

    hf, river, d_river = plan.terrain or natural_terrain(plan, spec.terrain, country_extent(plan.boundary), spec.seed)
    tg = TownGround(hf, river, d_river, plan.graph)
    wf = plan.waterfront
    if wf is not None:                                  # the harbour street stands clear of the sea
        from .geom2d import point_segment_distance
        from .terrain import SEA
        from .waterfront import QUAY_TOP
        g = plan.graph
        for n in g.adj:
            p = g.nodes[n]
            if min(point_segment_distance(p, a, b) for a, b in zip(wf.street, wf.street[1:])) < 0.6:
                tg.floors[n] = SEA + QUAY_TOP
    if spec.bridges in ("beam", "arch") and plan.river and river is not None:   # decks clear the water
        from .bridges import DECK_ABOVE_WATER, crossings
        g = plan.graph
        for a, b, c, _ in crossings(g, plan.river):
            f = float(river.water_at(*c)[0]) + DECK_ABOVE_WATER[spec.bridges] - Z[g.kind[g.key(a, b)]]
            for n in (a, b):
                tg.floors[n] = max(tg.floors.get(n, -math.inf), f)
    tg.grade_streets(spec.terrain.grade_weight)
    if plan.river:
        tg.exclude.append(_wide_river(plan))
    return tg


WOOD_MIX = {"oak": 3, "pine": 3, "birch": 2, "maple": 2, "willow": 1, "poplar": 1}


def _habitat(tg: TownGround, spec: TownSpec):
    """site(x, y, mix) -> species weights for that spot by moisture and slope of the natural ground, and
    slope_at(x, y) in degrees. With TerrainSettings.habitat False, site is None (the plain mixes)."""
    from .terrain import Heightfield, moisture

    hf = tg.hf
    slope = Heightfield(hf.x0, hf.y0, hf.cell, hf.slope_deg())
    if not spec.terrain.habitat:
        return None, slope
    wet = Heightfield(hf.x0, hf.y0, hf.cell, moisture(hf, tg.d_river))
    return (lambda x, y, mix: habitat_weights(mix, wet(x, y), slope(x, y))), slope


def _woodland(plan: StreetPlan, tg: TownGround, spec: TownSpec, keys, site, slope_at) -> list:
    """Woods in the countryside: patches of a low-frequency noise field covering `woodland` of it, planted
    on a jittered 16 m grid, clear of the town, the roads, the water and ground steeper than
    MAX_PLANT_SLOPE. Its own random numbers, so the town itself is unchanged."""
    import numpy as np

    from .geom2d import point_segment_distance
    from .terrain import SHORE, country_extent, fbm

    hf = tg.hf
    rng = random.Random(spec.seed + 307)
    nrng = np.random.default_rng(spec.seed + 307)
    patch = fbm(hf.shape, hf.cell, 260.0, 3, nrng)
    cut = float(np.quantile(patch, 1.0 - spec.terrain.woodland))
    wood = spec.wood_mix or WOOD_MIX
    x0, x1, y0, y1 = country_extent(plan.boundary)
    step, out = 16.0, []
    g = plan.graph
    coastal = spec.terrain.kind == "coastal"
    half = plan.settings.river_width / 2
    xs = np.arange(x0 + 40, x1 - 40, step)
    ys = np.arange(y0 + 40, y1 - 40, step)
    for y in ys:
        for x in xs:
            px, py = x + rng.uniform(-5, 5), y + rng.uniform(-5, 5)
            j, i = int((py - hf.y0) / hf.cell), int((px - hf.x0) / hf.cell)
            if patch[j, i] < cut or point_in_polygon(px, py, plan.boundary):
                continue
            if slope_at(px, py) > MAX_PLANT_SLOPE or (coastal and hf(px, py) < SHORE):
                continue
            if tg.d_river is not None and tg.d_river[j, i] < half + 12:
                continue
            if any(point_segment_distance((px, py), g.nodes[a], g.nodes[b]) < WIDTH[g.kind[(a, b)]] / 2 + 5
                   for a, b in g.edges_near((px, py), (px, py), 15.0)):
                continue
            mix = wood if site is None else site(px, py, wood)
            sp = pick(rng, mix)
            out.append((rng.choice(keys[sp]), {"x": round(px, 2), "y": round(py, 2),
                                               "rotation_deg": round(rng.uniform(-180, 180), 1),
                                               "scale": round(rng.uniform(0.75, 1.1), 3)}))
    return out


def _poly3(points, zs, color, offset, role, tg: TownGround | None, surface: bool = True) -> dict:
    """A ground polygon with a base height at each point; `offset` is its layer above that base."""
    pts = [[round(p[0], 3), round(p[1], 3), round(z, 3)] for p, z in zip(points, zs)]
    if surface and tg is not None:
        tg.surfaces.append(pts)
    return {"points": pts, "color": color, "z": offset, "role": role}


def _lot_heights(lots: list[Lot], tg: TownGround) -> dict[int, float]:
    """Each lot is a flat terrace at the height of the street in front of it; a block whose lots differ by
    less than BLOCK_FLAT becomes one terrace at their mean."""
    z = {}
    for lot in lots:
        p = mul(add(*lot.front), 0.5) if lot.front else centroid(lot.poly)
        z[id(lot)] = tg.street_z(p)
    if z and max(z.values()) - min(z.values()) < BLOCK_FLAT:
        m = sum(z.values()) / len(z)
        z = {k: m for k in z}
    return z


def _park(b: Block, tg: TownGround, ground: list, role: str = "park", color: str = COLORS["lawn"]) -> None:
    """A park (or the main square) is one tilted plane fitted to the streets around it."""
    from .terrain import plane_fit

    pts = [(p[0], p[1], tg.street_z(p)) for p in b.land]
    a, bb, c = plane_fit(pts)
    plane = lambda p: a * p[0] + bb * p[1] + c
    ground.append(_poly3(b.land, [plane(p) for p in b.land], color, Z["land"], role, tg))
    tg.add_terrace(b.land, plane, b.id, Z["land"])


def _off_shore(plan: StreetPlan, tg: TownGround, p) -> bool:
    """Whether p lies beyond the shore of a coastal town: on natural ground below the sea or, with a
    waterfront, seaward of the quay or sea wall."""
    from .terrain import SEA

    if tg.hf(*p) < SEA:
        return True
    return plan.waterfront is not None and plan.waterfront.beyond_wall(p)


def _ground_on_terrain(plan: StreetPlan, blocks: list[Block], use: dict, tg: TownGround,
                       coastal: bool = False) -> list[dict]:
    """The ground polygons of _ground, each with a height at every point: water, graded streets, centre
    lines, junctions, sidewalk strips and plazas. Lots and parks are added as terraces while they are laid
    out; the countryside and river banks are the terrain mesh."""
    from .terrain import plane_fit

    out = []
    g = plan.graph
    if plan.river_polygon and tg.river is not None:          # green banks on the floodplain, the water below
        n = len(plan.river)
        wz = tg.river.water_at(*zip(*plan.river))
        half = plan.settings.river_width / 2
        wl, wr = plan.river_polygon[:n], plan.river_polygon[n:][::-1]
        outer = polyline_buffer(plan.river, half + BANK)
        bl, br = outer[:n], outer[n:][::-1]
        strips = ((wl, wr, COLORS["water"], "water", Z["water"], 0.0),     # the water, bank to bank
                  (bl, wl, COLORS["bank"], "bank", Z["bank"], FLOODPLAIN),  # a green strip on each floodplain
                  (wr, br, COLORS["bank"], "bank", Z["bank"], FLOODPLAIN))
        for left, right, color, role, dz, rise in strips:
            for k in range(n - 1):
                quad = [left[k], right[k], right[k + 1], left[k + 1]]
                ref = (bl[k], br[k], bl[k + 1], br[k + 1]) if role == "water" else quad
                if all(tg.hf(*p) < SEA for p in ref):
                    continue                                  # out at sea: the river has reached it
                if coastal and role == "bank" and any(_off_shore(plan, tg, p) for p in quad):
                    continue                                  # the banks end at the shore, not out over the sea
                zq = [wz[k] + rise, wz[k] + rise, wz[k + 1] + rise, wz[k + 1] + rise]
                if signed_area(quad) < 0:
                    quad, zq = quad[::-1], zq[::-1]
                out.append(_poly3(quad, zq, color, dz, role, tg, surface=False))
    # streets, junctions and centre lines all take their heights from one smooth surface over the street
    # network (TownGround.surface_z), cut into pieces a few metres long, so where streets of different
    # grades meet they blend into each other instead of crossing as separate planar slabs
    pieces, marks, pads, query = [], [], [], []           # every height asked of the surface at once
    for (a, b), kind in g.kind.items():
        p, q = g.nodes[a], g.nodes[b]
        L = dist(p, q)
        u = unit(heading(p, q))
        n = mul((-u[1], u[0]), WIDTH[kind] / 2)
        rows = max(1, int(math.ceil(L / STREET_PIECE)))
        cols = max(1, int(math.ceil(WIDTH[kind] / STREET_PIECE)))
        pieces.append((kind, rows, cols, len(query)))
        query += [add(add(p, mul(u, L * i / rows)), mul(n, 2 * j / cols - 1)) for i in range(rows + 1) for j in range(cols + 1)]
        w = mul((-u[1], u[0]), 0.08)
        t = WIDTH[kind] / 2 + 3.0
        while t + 3.0 < L - WIDTH[kind] / 2 - 3.0:
            s0, s1 = add(p, mul(u, t)), add(p, mul(u, t + 3.0))
            marks.append((kind, [add(s0, mul(w, -1)), add(s1, mul(w, -1)), add(s1, w), add(s0, w)], len(query)))
            query += [s0, s1]
            t += 9.0
    for v, nbrs in g.adj.items():
        if len(nbrs) < 2:
            continue
        kinds = [g.kind[g.key(v, w)] for w in nbrs]
        r = max(WIDTH[k] for k in kinds) / 2
        c = g.nodes[v]
        pads.append(("main" if "main" in kinds else "local", len(query)))
        query += [c] + [add(c, mul(unit(2 * math.pi * i / PAD_SIDES), r * f)) for f in (0.5, 1.0) for i in range(PAD_SIDES)]
    zq = tg.surface_z(query)
    for kind, rows, cols, k0 in pieces:                   # each street in pieces a few metres long
        color = COLORS["main" if kind == "main" else "street"]
        at = lambda i, j: k0 + i * (cols + 1) + j
        for i in range(rows):
            for j in range(cols):
                ks = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                out.append(_poly3([query[k] for k in ks], [zq[k] for k in ks], color, Z[kind], kind, tg))
    for kind, quad, k0 in marks:
        z0, z1 = zq[k0], zq[k0 + 1]
        out.append(_poly3(quad, [z0, z1, z1, z0], COLORS["marking"], Z[kind] + 0.025, "marking", tg, surface=False))
    for k, k0 in pads:                                    # a fan, then a ring of quads, on the same surface
        color = COLORS["main" if k == "main" else "street"]
        c, mid, rim = k0, [k0 + 1 + i for i in range(PAD_SIDES)], [k0 + 1 + PAD_SIDES + i for i in range(PAD_SIDES)]
        for i in range(PAD_SIDES):
            j = (i + 1) % PAD_SIDES
            for ks in ([c, mid[i], mid[j]], [mid[i], rim[i], rim[j], mid[j]]):
                out.append(_poly3([query[x] for x in ks], [zq[x] for x in ks], color, Z[k] + 0.01, k, tg))
    for b in blocks:
        u = use[b.id]
        if not b.sidewalk:
            continue
        if u == "riverside":                    # left to the ground mesh: natural ground and the valley side
            continue
        if u == "plaza":
            pa, pb, pc = plane_fit([(p[0], p[1], tg.street_z(p)) for p in b.sidewalk])
            out.append(_poly3(b.sidewalk, [pa * p[0] + pb * p[1] + pc for p in b.sidewalk], COLORS["paving"],
                              Z["sidewalk"], "sidewalk", tg))
            continue
        out += _sidewalk_strips(b.sidewalk, 3.5, tg)
    return out


def _bridges(plan: StreetPlan, spec: TownSpec, tg: TownGround | None):
    """The bridge structures (urban.bridges) for every street crossing the river: (mesh or None, count)."""
    from .bridges import bridge_mesh
    from .terrain import CHANNEL

    if not plan.river:
        return None, 0
    half = plan.settings.river_width / 2
    if tg is None:                                   # flat ground: parapets on the street surface
        return bridge_mesh(spec.bridges, plan.graph, plan.river, half, WIDTH.__getitem__,
                           lambda a, b, p: Z[plan.graph.kind[plan.graph.key(a, b)]],
                           lambda p: Z["water"], lambda p: Z["water"] - 1.0, lambda p: 0.0, flat=True)
    g = plan.graph
    water = (lambda p: float(tg.river.water_at(*p)[0])) if tg.river is not None else (lambda p: 0.0)
    return bridge_mesh(spec.bridges, g, plan.river, half, WIDTH.__getitem__,
                       lambda a, b, p: tg.edge_z(a, b, p) + Z[g.kind[g.key(a, b)]],
                       water, lambda p: water(p) - CHANNEL, lambda p: tg.hf(*p), flat=False)


def _quay(plan: StreetPlan, tg: TownGround, ground: list[dict]) -> list:
    """The quay (or promenade walk) between the harbour street and the water, as ground polygons at the
    street's height, except across the river mouth (the bridge). The sea floor in front of a quay wall is
    dredged; in front of a promenade the beach keeps its natural shape. Returns the apron pieces."""
    from .waterfront import COLORS as WF_COLORS
    from .waterfront import DREDGE_BACK, DREDGE_OUT, apron, strip

    wf = plan.waterfront
    lay = wf.settings.layout
    river = polyline_buffer(plan.river, plan.settings.river_width / 2 + BANK + 4.0) if plan.river else None

    def skip(quad):
        if river is None:
            return False
        if any(point_in_polygon(p[0], p[1], river) for p in quad):
            return True
        return any(segment_intersection(quad[i], quad[(i + 1) % 4], a, b)
                   for i in range(4) for a, b in zip(plan.river, plan.river[1:]))

    pieces = apron(wf, tg.street_z, skip)
    for _, quad, zs in pieces:
        ground.append(_poly3(quad, zs, WF_COLORS[lay["role"]], Z["sidewalk"], lay["role"], tg))
    floor = lay["floor"] if lay["floor"] is not None else math.inf
    tg.cuts.append((strip(wf, DREDGE_BACK, DREDGE_OUT), floor))
    if wf.settings.kind == "harbour":                   # a dredged basin in front of part of the quay
        from .harbour import BASIN_FLOOR, basin_cut, basin_site
        wf.basin = basin_site(wf, pieces, plan.river, plan.centre)
        if wf.basin is not None:
            tg.cuts.append((basin_cut(wf, wf.basin, DREDGE_BACK), BASIN_FLOOR))
    return pieces


def _finish_waterfront(plan: StreetPlan, tg: TownGround, pieces, meshes: list, hf) -> dict:
    """The quay or sea wall mesh, sand on a promenade's beach, and statistics."""
    import numpy as np

    from .terrain import SEA, _rasterise
    from .waterfront import BEACH_WIDTH, strip, walls

    wf = plan.waterfront
    lay = wf.settings.layout
    wall = walls(wf, pieces, tg.hf, Z["sidewalk"])
    if wall:
        meshes.append(wall)
    if lay["floor"] is None:                            # the beach below a promenade is sand
        beach = (_rasterise([strip(wf, 0.0, BEACH_WIDTH)], hf) > 0) & (hf.h > SEA - 1.5)
        if beach.any():
            ground_mesh = next(m for m in meshes if (m.get("source") or {}).get("kind") == "terrain")
            meshes[meshes.index(ground_mesh)] = hf.to_mesh(roles=np.where(beach, 2, 0))
    L = sum(dist(wf.edge[k], wf.edge[k + 1]) for k, _, _ in pieces)
    tops = [z for _, _, zs in pieces for z in zs]
    out = {
        "kind": wf.settings.kind,
        "harbour_street_km": plan.stats.get("harbour_street_km", 0.0),
        "quay_m" if lay["floor"] is not None else "promenade_m": round(L),
        "quay_top_m": [round(min(tops), 2), round(max(tops), 2)] if tops else None,
        "wall_faces": len(wall["faces"]) if wall else 0,
    }
    if wf.settings.kind == "harbour":
        out["harbour"] = _harbour(wf, pieces, hf, meshes)
    return out


def _harbour(wf, pieces, hf, meshes: list) -> dict:
    """The breakwater and jetties of a harbour basin, on the finished sea bed."""
    from .harbour import breakwater_line, breakwater_mesh, jetties_mesh, quay_top_along

    basin = getattr(wf, "basin", None)
    if basin is None:
        return {"basin_m": 0, "breakwater_m": 0, "jetties": 0, "faces": 0}
    line = breakwater_line(wf, basin)
    bw = breakwater_mesh(line, hf)
    jt, n = jetties_mesh(wf, basin, quay_top_along(wf, pieces, Z["sidewalk"]), hf)
    meshes.append(bw)
    if jt is not None:
        meshes.append(jt)
    return {"basin_m": round(basin.length), "breakwater_m": round(sum(dist(a, b) for a, b in zip(line, line[1:]))),
            "jetties": n, "faces": len(bw["faces"]) + (len(jt["faces"]) if jt else 0)}


def _sidewalk_strips(ring: Polygon, width: float, tg: TownGround) -> list[dict]:
    """A block's sidewalk as one strip per edge (plus a corner piece at each vertex), each at the height of
    the street beside it."""
    if signed_area(ring) < 0:
        ring = ring[::-1]
    out = []
    n = len(ring)
    inner = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        L = dist(a, b)
        if L < 1e-6:
            inner.append(None)
            continue
        m = mul((-(b[1] - a[1]) / L, (b[0] - a[0]) / L), width)      # inward for a counter-clockwise ring
        inner.append((add(a, m), add(b, m)))
    items = []
    for i in range(n):
        if inner[i] is None:
            continue
        a, b = ring[i], ring[(i + 1) % n]
        ia, ib = inner[i]
        k = max(1, int(math.ceil(dist(a, b) / SIDEWALK_PIECE)))   # one block edge can run past several streets
        for j in range(k):
            t0, t1 = j / k, (j + 1) / k
            items.append(("strip", [_lerp(a, b, t0), _lerp(a, b, t1), _lerp(ia, ib, t1), _lerp(ia, ib, t0)]))
        prev = inner[i - 1]
        if prev is not None and dist(prev[1], inner[i][0]) > 0.05:
            tri = [a, inner[i][0], prev[1]] if signed_area([a, inner[i][0], prev[1]]) > 0 else [a, prev[1], inner[i][0]]
            items.append(("corner", tri, a))
    zs = tg.surface_z([p for it in items for p in (it[1][:2] if it[0] == "strip" else [it[2]])])
    k = 0
    for it in items:                                      # each at the height of the street beside it
        if it[0] == "strip":
            zq = zs[k:k + 2]
            k += 2
            out.append(_poly3(it[1], zq + zq[::-1], COLORS["sidewalk"], Z["sidewalk"], "sidewalk", tg))
        else:
            out.append(_poly3(it[1], [zs[k]] * 3, COLORS["sidewalk"], Z["sidewalk"], "sidewalk", tg))
            k += 1
    return out


STREET_PIECE = 4.0         # on terrain, streets are cut into pieces about this size, each corner on the street surface
PAD_SIDES = 12             # a junction on terrain is a fan of this many triangles
BANK = 9.0                 # width of the green bank strip each side of the water, on the floodplain (m)
SIDEWALK_PIECE = 8.0       # sidewalk strips are cut into pieces this long, each at the street's height beside it


def _lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


STANDING = ("sidewalk", "centre", "mixed", "residential", "retail", "park", "square")   # surfaces plants stand on
FURNITURE_STANDING = STANDING + ("quay", "promenade")


def _stand_on(ground: list[dict], roles, items: list[dict], hf, layer: bool = False) -> None:
    """Set each placement's z to the highest town surface of the given roles under it, else the ground
    (hf; None: 0). layer adds the surface's layer offset (furniture stands on top of the paving; plants
    are rooted at the base, as they always were)."""
    from .terrain import plane_fit

    cell = 20.0
    buckets: dict = {}
    for g in ground:
        if g["role"] not in roles:
            continue
        poly = [(p[0], p[1]) for p in g["points"]]
        xs, ys = zip(*poly)
        a, b, c = plane_fit(g["points"]) if len(g["points"][0]) == 3 else (0.0, 0.0, 0.0)
        item = (poly, (a, b, c + (g["z"] if layer else 0.0)))
        for i in range(int(math.floor(min(xs) / cell)), int(math.floor(max(xs) / cell)) + 1):
            for j in range(int(math.floor(min(ys) / cell)), int(math.floor(max(ys) / cell)) + 1):
                buckets.setdefault((i, j), []).append(item)
    for pl in items:
        x, y = pl["x"], pl["y"]
        under = [a * x + b * y + c for poly, (a, b, c) in buckets.get((math.floor(x / cell), math.floor(y / cell)), [])
                 if point_in_polygon(x, y, poly)]
        pl["z"] = round(max(under) if under else hf(x, y) if hf is not None else 0.0, 2)


def _finish_terrain(tg: TownGround, plan: StreetPlan, ground: list[dict], plants: list[dict], cameras: dict,
                    coastal: bool = False):
    """Walls, the conformed ground mesh, the height of every plant (on the town surface under it, else on
    the ground mesh), camera height and statistics."""
    import numpy as np

    from .terrain import plane_fit

    tg.build_walls(Z["sidewalk"])
    hf = tg.conform()
    _stand_on(ground, STANDING, plants, hf)
    meshes = [hf.to_mesh()]
    if coastal:
        from .terrain import country_extent, sea_mesh
        meshes.append(sea_mesh(country_extent(plan.boundary)))
    walls = tg.walls_mesh()
    if walls:
        meshes.append(walls)
    cam = cameras.get("street")
    if cam:
        zc = tg.street_z(tuple(cam["location"][:2]))
        cam["location"][2] = round(cam["location"][2] + zc, 2)
        cam["target"][2] = round(cam["target"][2] + tg.street_z(tuple(cam["target"][:2])), 2)
    grades = tg.grades()
    from .terrain import _rasterise
    inside = _rasterise([plan.boundary], tg.hf) > 0
    nat = sea = tg.hf.h[inside]
    if coastal:
        nat = nat[nat >= 0.0]                       # relief and averages over the land
    heights = tg.wall_heights()
    cut = [abs(tg.node_z[n] - tg.hf(*plan.graph.nodes[n])) for n in tg.node_z]
    stats = {
        "relief_m": round(float(np.percentile(nat, 99) - np.percentile(nat, 1)), 1),
        "centre_above_mean_m": round(tg.hf(*plan.centre) - float(nat.mean()), 1),
        "street_grade_median": round(float(np.median(grades)), 3),
        "street_grade_p90": round(float(np.percentile(grades, 90)), 3),
        "streets_over_10pct": round(float((grades > 0.10).mean()), 3),
        "streets_over_15pct": round(float((grades > 0.15).mean()), 3),
        "junction_cut_fill_max_m": round(max(cut), 2) if cut else 0.0,
        "walls": len(tg.walls),
        "wall_max_m": round(max(heights), 2) if heights else 0.0,
        "grid_cells": list(hf.shape),
        **({"sea_share_in_town": round(float((sea < 0).mean()), 3)} if coastal else {}),
    }
    return meshes, hf, stats


def _cameras(plan: StreetPlan) -> dict:
    """Eye level on a main road coming into town, looking towards the centre."""
    g = plan.graph
    R = plan.settings.radius
    best = None
    for (a, b), k in g.kind.items():
        if k != "main":
            continue
        for v in (a, b):
            d = dist(g.nodes[v], plan.centre)
            if best is None or abs(d - 0.55 * R) < abs(best[0] - 0.55 * R):
                best = (d, g.nodes[v])
    if best is None:
        return {}
    p = best[1]
    toward = unit(heading(p, plan.centre))
    side = (-toward[1] * 2.5, toward[0] * 2.5)
    return {"street": {"location": [p[0] + side[0], p[1] + side[1], 1.7], "target": [plan.centre[0], plan.centre[1], 6.0], "lens": 24}}


def main() -> None:
    from .town import plan_view
    p = argparse.ArgumentParser(description="Generate a whole town: streets, lots, buildings and plants")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--radius", type=float, default=420.0)
    p.add_argument("--no-river", action="store_true")
    p.add_argument("--plan", help="plan view: a .png file, or a folder for several seeds")
    p.add_argument("--render", action="store_true")
    p.add_argument("--views", nargs="+", default=["aerial", "top", "street"])
    p.add_argument("--resolution", type=int, default=1600)
    p.add_argument("--engine", default="WORKBENCH", choices=["WORKBENCH", "EEVEE", "CYCLES"])
    p.add_argument("--detail", choices=["lowpoly", "full"], default="lowpoly",
                   help="plant detail: full has about 8x the faces (high-detail renders)")
    p.add_argument("--terrain", choices=["flat", "rolling", "hill_town", "valley", "coastal"], default="flat",
                   help="ground shape (flat: as before terrain existed)")
    p.add_argument("--coast", default="south", help="coastal: direction of the sea (north, south-east, ...)")
    p.add_argument("--flat-streets", action="store_true", help="grow streets as on flat ground (no slope steering)")
    p.add_argument("--woodland", type=float, default=0.0, help="share of the countryside under woods (0-0.6)")
    p.add_argument("--plain-species", action="store_true", help="plant mixes not adjusted to moisture and slope")
    p.add_argument("--relief", choices=["gentle", "moderate", "steep"], default="moderate")
    p.add_argument("--bridges", choices=["plain", "beam", "arch"], default="plain",
                   help="bridge structures: plain (the street only), beam (slab, piers, parapets) or arch (stone)")
    p.add_argument("--waterfront", choices=["none", "promenade", "quay", "harbour"], default="none",
                   help="coastal: a harbour street along the shore, with a quay or a promenade; harbour adds a "
                        "basin with a breakwater and jetties")
    p.add_argument("--flythrough", action="store_true",
                   help="also render a fly-through video (flythrough.mp4): in over a main road, then round the centre")
    p.add_argument("--seconds", type=float, default=12.0, help="fly-through length (s)")
    p.add_argument("--fps", type=int, default=24, help="fly-through frames per second")
    p.add_argument("--video-width", type=int, default=1280, help="fly-through width in pixels (16:9)")
    p.add_argument("--samples", type=int, default=None,
                   help="Eevee / Cycles samples a pixel (fly-through default 16, denoised in Cycles)")
    p.add_argument("--save-blend")
    p.add_argument("--workspace", default="workspace")
    args = p.parse_args()
    from .spec import BEARING
    from .terrain import RELIEF
    for seed in args.seeds:
        t0 = time.time()
        terrain = None if args.terrain == "flat" else TerrainSettings(
            kind=args.terrain, relief=RELIEF[args.relief], slope_aware=not args.flat_streets,
            woodland=args.woodland, habitat=not args.plain_species,
            coast=math.radians(BEARING[args.coast]) if args.terrain == "coastal" else None)
        if args.terrain == "coastal":                     # the river runs to the sea
            spec_streets = StreetSettings(radius=args.radius, river=not args.no_river, river_angle=terrain.coast)
        else:
            spec_streets = StreetSettings(radius=args.radius, river=not args.no_river)
        from .waterfront import WaterfrontSettings
        wf = None if args.waterfront == "none" else WaterfrontSettings(kind=args.waterfront)
        spec = TownSpec(streets=spec_streets, seed=seed, plant_detail=args.detail, terrain=terrain, waterfront=wf,
                        bridges=None if args.bridges == "plain" else args.bridges)
        town, parts = make_generated_town(spec)
        s = town.stats
        print(f"seed {seed}: {time.time() - t0:.1f} s | {s.get('buildings', 0)} buildings "
              f"({s['building_designs']} designs), {s['plants']} plants, {s['lots']} lots, "
              f"{s['instances']} objects, {s['faces_in_scene']:,} faces | land use {s['land_use']}")
        if "terrain" in s:
            print(f"   terrain: {s['faces_terrain']:,} faces | {s['terrain']}")
        if "bridges" in s:
            print(f"   bridges: {s['bridges']}")
        if "waterfront" in s:
            print(f"   waterfront: {s['waterfront']}")
        if args.plan:
            out = Path(args.plan)
            if out.suffix != ".png":
                out = out / f"town_{seed}.png"
            print(f"   plan view: {plan_view(town, out, size=1400)}")
        if args.render:
            from .scene import render_scene
            t1 = time.time()
            res = render_scene(town.scene(), Path(args.workspace), views=tuple(args.views), resolution=args.resolution,
                               engine=args.engine, run_id=f"generated_{seed}" + ("" if terrain is None else f"_{args.terrain}"),
                               save_blend=args.save_blend)
            st = res.stats
            print(f"   Blender: {st['unique_meshes']} meshes, {st['objects']} objects, build {st['build_seconds']} s, "
                  f"render {st['render_seconds']} s, total {time.time() - t1:.1f} s")
            for view, path in res.renders.items():
                print(f"   {view}: {path}")
        if args.flythrough:
            from .flythrough import flight_path
            from .scene import render_scene
            t1 = time.time()
            town.cameras["flythrough"] = flight_path(town, parts["plan"], seconds=args.seconds, fps=args.fps)
            tag = "" if terrain is None else f"_{args.terrain}"
            res = render_scene(town.scene(), Path(args.workspace), views=("flythrough",), resolution=args.video_width,
                               engine=args.engine, run_id=f"flythrough_{seed}{tag}",
                               timeout_s=max(600, int(60 * args.seconds * args.fps)),
                               samples=args.samples or (16 if args.engine != "WORKBENCH" else None), device="auto")
            v = res.stats["flythrough"]
            print(f"   fly-through: {v['frames']} frames at {v['size'][0]}x{v['size'][1]}, {res.stats.get('engine')} "
                  f"{res.stats.get('device', '')}, {v['frame_seconds']} s a frame, "
                  f"total {time.time() - t1:.0f} s")
            print(f"   video: {v['video'] or 'no encoder found; frames in ' + v['frames_dir']}")


if __name__ == "__main__":
    main()
