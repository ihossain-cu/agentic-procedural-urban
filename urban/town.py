"""A demonstration town: a grid of blocks with streets, buildings facing the streets, street trees,
courtyard planting and parks, rendered as ONE Blender scene with shared meshes.

    python -m urban.town --plan docs/town_plan.png                # layout only, no Blender
    python -m urban.town --render                                 # aerial and top-down Blender renders
    python -m urban.town --blocks 6 5 --parks 2 --render          # a bigger town
    python -m urban.town --blocks 12 12 --parks 10 --stats-only   # how big a scene gets

The street grid is fixed here; the district generator (next milestone) will replace it with generated
street networks and parcels. Buildings are sampled designs from agentic-procedural-buildings (pba), plants
are species varieties from agentic-procedural-plants (flora); both become plain meshes (urban.meshes).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pba.spec import BuildingSpec, sample_spec

from .meshes import building_mesh, material_color, plant_meshes
from .scene import scene_payload
from .vegetation import Rect, keys_by_species, rect_poly, scatter, street_trees

COLORS = {"street": "#55575a", "sidewalk": "#b8b2a6", "yard": "#8fa66b", "lawn": "#6f9a4f", "path": "#d8c9a3"}
Z = {"street": 0.0, "sidewalk": 0.03, "yard": 0.06, "lawn": 0.06, "path": 0.09}


@dataclass
class TownSettings:
    blocks: tuple[int, int] = (3, 3)
    block: float = 90.0            # block side, sidewalk included (m)
    street: float = 14.0           # carriageway width (m)
    sidewalk: float = 3.5
    parks: int = 1                 # blocks given over to parks, chosen nearest the centre
    building_types: int = 16       # distinct building designs (shared meshes)
    setback: float = 1.0           # from the lot edge to the facade (m)
    max_footprint: tuple[float, float] = (34.0, 26.0)   # width along the street, depth (m)
    plant_varieties: int = 3       # varieties per species
    street_species: tuple[str, ...] = ("maple", "oak", "birch", "poplar")
    street_tree_spacing: float = 10.0
    park_mix: dict = field(default_factory=lambda: {"oak": 3, "maple": 3, "birch": 2, "pine": 2, "willow": 1})
    park_spacing: float = 9.0
    shrub_spacing: float = 4.0
    courtyard_mix: dict = field(default_factory=lambda: {"birch": 1, "maple": 1, "shrub": 2})
    courtyard_spacing: float = 7.0
    seed: int = 0


@dataclass
class Town:
    meshes: dict[str, dict]                 # raw meshes: buildings ("bld00", ...) and plants ("oak_0", ...)
    buildings: dict[str, BuildingSpec]      # the building designs behind the "bld" meshes
    instances: list[tuple[str, dict]]
    ground: list[dict]
    footprints: list[tuple[str, Rect]]
    extent: Rect
    cameras: dict
    stats: dict
    outlines: list = field(default_factory=list)   # (key, corner polygon) of rotated buildings, for plan views
    terrain: list = field(default_factory=list)    # raw meshes in world coordinates: ground grid, retaining walls
    heightfield: object = None                     # urban.terrain.Heightfield of the ground, for plan views

    def scene(self) -> dict:
        """The scene payload for urban.scene.render_scene (or any other renderer)."""
        return scene_payload(self.meshes, self.instances, self.ground, self.cameras, terrain=self.terrain or None)


def rotated_rect(local: Rect, rotation_deg: float, x: float = 0.0, y: float = 0.0) -> Rect:
    a = math.radians(rotation_deg)
    ca, sa = math.cos(a), math.sin(a)
    pts = [(x + ca * px - sa * py, y + sa * px + ca * py) for px in local[:2] for py in local[2:]]
    xs, ys = zip(*pts)
    return min(xs), max(xs), min(ys), max(ys)


def overlaps(a: Rect, b: Rect, gap: float = 0.0) -> bool:
    return a[0] < b[1] + gap and b[0] < a[1] + gap and a[2] < b[3] + gap and b[2] < a[3] + gap


def building_catalog(rng: random.Random, n: int, max_fp: tuple[float, float]):
    """n sampled designs that fit a lot edge; returns specs and their raw meshes."""
    specs, meshes = {}, {}
    for _ in range(50 * n):
        if len(specs) == n:
            break
        s = sample_spec(rng)
        m = building_mesh(s)
        x0, x1, y0, y1, _, _ = m["bbox"]
        if x1 - x0 <= max_fp[0] and y1 - y0 <= max_fp[1]:
            key = f"bld{len(specs):02d}"
            specs[key], meshes[key] = s, m
    return specs, meshes


# front of a building = local -y; rotation that turns it towards the street on each lot edge
EDGES = {"south": 0.0, "east": 90.0, "north": 180.0, "west": -90.0}


def place_buildings(lot: Rect, local: dict[str, Rect], rng: random.Random, setback: float) -> list[tuple[str, dict, Rect]]:
    """Walk along each lot edge placing buildings that face the street, skipping any that would overlap."""
    placed: list[tuple[str, dict, Rect]] = []
    keys = list(local)
    for edge, rot in EDGES.items():
        along_x = edge in ("south", "north")
        cursor = (lot[0] if along_x else lot[2]) + rng.uniform(0.5, 3.0)
        end = lot[1] if along_x else lot[3]
        misses = 0
        while misses < 4:
            key = rng.choice(keys)
            r = rotated_rect(local[key], rot)
            size = (r[1] - r[0]) if along_x else (r[3] - r[2])
            if cursor + size > end - 0.5:
                misses += 1
                continue
            if edge == "south":
                x, y = cursor - r[0], lot[2] + setback - r[2]
            elif edge == "north":
                x, y = cursor - r[0], lot[3] - setback - r[3]
            elif edge == "east":
                x, y = lot[1] - setback - r[1], cursor - r[2]
            else:
                x, y = lot[0] + setback - r[0], cursor - r[2]
            world = rotated_rect(local[key], rot, x, y)
            if any(overlaps(world, p[2], 1.0) for p in placed):
                cursor += 2.0          # a corner building is in the way: slide along the edge
                continue
            placed.append((key, {"x": round(x, 2), "y": round(y, 2), "rotation_deg": rot}, world))
            cursor += size + rng.uniform(1.5, 4.0)
            misses = 0
    return placed


def make_town(settings: TownSettings | None = None, plants: dict[str, dict] | None = None) -> Town:
    """Lay out the town. `plants` (raw meshes keyed species_k) defaults to flora's low-poly varieties."""
    st = settings or TownSettings()
    rng = random.Random(st.seed)
    bx, by = st.blocks
    pitch = st.block + st.street
    W, H = bx * st.block + (bx - 1) * st.street, by * st.block + (by - 1) * st.street
    extent = (-W / 2 - st.street, W / 2 + st.street, -H / 2 - st.street, H / 2 + st.street)

    species = set(st.street_species) | set(st.park_mix) | set(st.courtyard_mix) | {"shrub"}
    raw = plants if plants is not None else plant_meshes({s: st.plant_varieties for s in sorted(species)}, seed=st.seed)
    keys = keys_by_species(raw)
    buildings, bmeshes = building_catalog(rng, st.building_types, st.max_footprint)
    local = {k: tuple(m["bbox"][:4]) for k, m in bmeshes.items()}

    ground = [{"points": rect_poly(extent), "color": COLORS["street"], "z": Z["street"], "role": "street"}]
    instances: list[tuple[str, dict]] = []
    footprints: list[tuple[str, Rect]] = []
    blocks = {(i, j): ((i - (bx - 1) / 2) * pitch, (j - (by - 1) / 2) * pitch) for i in range(bx) for j in range(by)}
    parks = set(sorted(blocks, key=lambda b: (math.hypot(*blocks[b]), b))[:st.parks])
    groups: Counter = Counter()
    sidewalks: list[tuple[Rect, Rect]] = []

    for b, (cx, cy) in blocks.items():
        h = st.block / 2
        outer = (cx - h, cx + h, cy - h, cy + h)
        lot = (outer[0] + st.sidewalk, outer[1] - st.sidewalk, outer[2] + st.sidewalk, outer[3] - st.sidewalk)
        sidewalks.append((outer, lot))
        ground.append({"points": rect_poly(outer), "color": COLORS["sidewalk"], "z": Z["sidewalk"], "role": "sidewalk"})
        if b in parks:
            ground.append({"points": rect_poly(lot), "color": COLORS["lawn"], "z": Z["lawn"], "role": "lawn"})
            paths = [(cx - 1.6, cx + 1.6, lot[2], lot[3]), (lot[0], lot[1], cy - 1.6, cy + 1.6)]
            ground += [{"points": rect_poly(p), "color": COLORS["path"], "z": Z["path"], "role": "path"} for p in paths]
            trees = scatter(rect_poly(lot), st.park_mix, keys, rng, st.park_spacing, avoid=paths, margin=2.5)
            groups["park trees"] += len(trees)
            near = [(p["x"] - 2.5, p["x"] + 2.5, p["y"] - 2.5, p["y"] + 2.5) for _, p in trees]
            shrubs = scatter(rect_poly(lot), {"shrub": 1}, keys, rng, st.shrub_spacing, avoid=paths + near,
                             margin=1.0, scale=(0.7, 1.2), max_points=int(lot[1] - lot[0]))
            groups["park shrubs"] += len(shrubs)
            instances += trees + shrubs
            continue
        ground.append({"points": rect_poly(lot), "color": COLORS["yard"], "z": Z["yard"], "role": "yard"})
        placed = place_buildings(lot, local, rng, st.setback)
        instances += [(k, p) for k, p, _ in placed]
        footprints += [(k, r) for k, _, r in placed]
        groups["buildings"] += len(placed)
        yard = scatter(rect_poly(lot), st.courtyard_mix, keys, rng, st.courtyard_spacing,
                       avoid=[r for _, _, r in placed], margin=3.0, scale=(0.55, 0.8), max_points=12)
        groups["courtyard plants"] += len(yard)
        instances += yard

    # street trees: one species per street, on the sidewalks, clear of the junctions
    xs = [blocks[(i, 0)][0] - st.block / 2 - st.street / 2 for i in range(bx)] + [blocks[(bx - 1, 0)][0] + st.block / 2 + st.street / 2]
    ys = [blocks[(0, j)][1] - st.block / 2 - st.street / 2 for j in range(by)] + [blocks[(0, by - 1)][1] + st.block / 2 + st.street / 2]
    lines = [((x, ys[k]), (x, ys[k + 1])) for x in xs for k in range(by)] + \
            [((xs[k], y), (xs[k + 1], y)) for y in ys for k in range(bx)]
    offset, gap = st.street / 2 + 1.2, st.street / 2 + st.sidewalk + 2.0
    for n, (a, b) in enumerate(lines):
        sp = st.street_species[n % len(st.street_species)]
        row = street_trees(a, b, offset, st.street_tree_spacing, keys[sp], rng, end_gap=gap)
        row = [(k, p) for k, p in row
               if any(_on_sidewalk(p["x"], p["y"], o, l) for o, l in sidewalks)]   # not where there is no block
        groups["street trees"] += len(row)
        instances += row

    meshes = {**bmeshes, **raw}
    plants_in_scene = [k for k, _ in instances if k in raw]
    stats = {
        **dict(groups), "plants": len(plants_in_scene), "instances": len(instances),
        "building_designs": len(buildings), "plant_varieties": len(raw),
        "faces_in_scene": sum(len(meshes[k]["faces"]) for k, _ in instances),
        "species": dict(Counter(k.rsplit("_", 1)[0] for k in plants_in_scene)),
        "extent_m": [round(extent[1] - extent[0], 1), round(extent[3] - extent[2], 1)],
    }
    # eye-level camera down the middle of the central north-south street, looking north
    mid = xs[len(xs) // 2]
    cameras = {"street": {"location": [mid + st.street / 4, ys[0] + 6.0, 1.7], "target": [mid, ys[-1], 6.0]}}
    return Town(meshes, buildings, instances, ground, footprints, extent, cameras, stats)


def _on_sidewalk(x, y, outer: Rect, lot: Rect) -> bool:
    inside = outer[0] <= x <= outer[1] and outer[2] <= y <= outer[3]
    return inside and not (lot[0] < x < lot[1] and lot[2] < y < lot[3])


# ---------------------------------------------------------------- plan view (no Blender)

def plan_view(town: Town, path: Path, size: int = 1024) -> Path:
    """Top-down drawing of the layout: ground, building footprints and plant crowns to scale."""
    from PIL import Image, ImageDraw

    x0, x1, y0, y1 = town.extent
    s = size / max(x1 - x0, y1 - y0)
    px = lambda x, y: ((x - x0) * s, size - (y - y0) * s)
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img, "RGBA")
    hf = getattr(town, "heightfield", None)
    if hf is not None:
        d.rectangle([0, 0, size, size], fill=COUNTRY)
        if any((m.get("source") or {}).get("kind") == "sea" for m in town.terrain):
            img.paste(WATER, mask=_below_sea(hf, (x0, x1, y0, y1), size))
        sand = _role_mask(town, hf, "sand", (x0, x1, y0, y1), size)    # a promenade's beach
        if sand is not None:
            img.paste(SAND, mask=sand)
    for poly in sorted(town.ground, key=lambda p: p["z"]):
        d.polygon([px(p[0], p[1]) for p in poly["points"]], fill=poly["color"])
    if hf is not None:                               # hillshade and 5 m contours over the ground
        img = _shade(img, hf, (x0, x1, y0, y1), size)
        d = ImageDraw.Draw(img, "RGBA")
    for m in town.terrain:                           # a harbour's breakwater and jetties, from above
        if (m.get("source") or {}).get("kind") in PLAN_MESHES:
            _draw_tops(d, m, px)
    if town.outlines:
        for key, poly in town.outlines:
            d.polygon([px(*p) for p in poly], fill=material_color(town.meshes[key], "wall"), outline="#333333")
    else:
        for key, r in town.footprints:
            d.rectangle([px(r[0], r[3]), px(r[1], r[2])], fill=material_color(town.meshes[key], "wall"), outline="#333333")
    for key, p in town.instances:
        if key in town.buildings:
            continue
        m = town.meshes[key]
        if (m.get("source") or {}).get("kind") in ("furniture", "hedge"):   # lamps, benches, hedges from above
            _draw_tops(d, m, px, p)
            continue
        rad = max(m["radius"] * p.get("scale", 1.0) * s * 0.8, 1.5)
        cx, cy = px(p["x"], p["y"])
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=material_color(m, "leaf") + "dd", outline="#1f3a1a")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


COUNTRY = "#9fb57f"


PLAN_MESHES = ("breakwater", "jetties", "boundaries")


def _draw_tops(d, m: dict, px, placement: dict | None = None) -> None:
    """Draw the upward-facing faces of a raw mesh in their material colours, lowest first: in world
    coordinates, or placed by an instance's placement."""
    verts = m["verts"]
    if placement is not None:
        th = math.radians(placement.get("rotation_deg", 0.0))
        c, s, k = math.cos(th), math.sin(th), placement.get("scale", 1.0)
        verts = [(placement["x"] + k * (c * v[0] - s * v[1]), placement["y"] + k * (s * v[0] + c * v[1]), v[2])
                 for v in verts]
    tops = []
    for f, k in zip(m["faces"], m["face_materials"]):
        pts = [verts[i] for i in f]
        nz = sum((pts[i][0] - pts[(i + 1) % len(pts)][0]) * (pts[i][1] + pts[(i + 1) % len(pts)][1])
                 for i in range(len(pts)))
        if nz > 1e-6:
            tops.append((max(p[2] for p in pts), pts, m["materials"][k]["color"]))
    for _, pts, col in sorted(tops, key=lambda t: t[0]):
        d.polygon([px(p[0], p[1]) for p in pts], fill=col)


WATER = "#6f9fc4"


SAND = "#d8c99a"


def _role_mask(town: Town, hf, role: str, extent, size: int):
    """Mask of the plan where the ground grid's quads have the given material role (above the sea), or
    None when the grid has no such role."""
    import numpy as np
    from PIL import Image

    grid = next((m for m in town.terrain if (m.get("source") or {}).get("kind") == "terrain"), None)
    roles = [r["role"] for r in grid["materials"]] if grid else []
    if role not in roles:
        return None
    ny, nx = hf.shape
    fm = np.array(grid["face_materials"]).reshape(ny - 1, nx - 1) == roles.index(role)
    x0, x1, y0, y1 = extent
    span = max(x1 - x0, y1 - y0)
    s = np.arange(size) + 0.5
    X, Y = np.meshgrid(x0 + s / size * span, y0 + (size - s) / size * span)
    i = np.clip(((X - hf.x0) / hf.cell).astype(int), 0, nx - 2)
    j = np.clip(((Y - hf.y0) / hf.cell).astype(int), 0, ny - 2)
    return Image.fromarray((fm[j, i] & (hf.sample(X, Y) >= 0.0)) * np.uint8(255))


def _below_sea(hf, extent, size: int):
    """Mask of the plan where the ground is under the sea."""
    import numpy as np
    from PIL import Image

    x0, x1, y0, y1 = extent
    span = max(x1 - x0, y1 - y0)
    s = np.arange(size) + 0.5
    X, Y = np.meshgrid(x0 + s / size * span, y0 + (size - s) / size * span)
    return Image.fromarray(((hf.sample(X, Y) < 0.0) * 255).astype("uint8"))


def _shade(img, hf, extent, size: int, contour: float = 5.0):
    """Multiply the plan by a hillshade (light from the north-west) and darken every `contour` metres."""
    import numpy as np
    from PIL import Image

    x0, x1, y0, y1 = extent
    span = max(x1 - x0, y1 - y0)
    s = np.arange(size) + 0.5
    X, Y = np.meshgrid(x0 + s / size * span, y0 + (size - s) / size * span)
    H = hf.sample(X, Y)
    px = span / size
    gy, gx = np.gradient(H, px)
    gy = -gy                                         # image rows run south
    nz = 1.0 / np.sqrt(1 + gx ** 2 + gy ** 2)
    lx, ly, lz = -0.5, 0.5, 0.7071
    shade = np.clip((-gx * lx - gy * ly + lz) * nz / 1.0, 0, 1)
    k = 0.55 + 0.45 * shade / max(shade.mean(), 1e-6) * 0.8
    band = np.floor(H / contour)
    edge = np.zeros_like(band, dtype=bool)
    edge[:, 1:] |= band[:, 1:] != band[:, :-1]
    edge[1:, :] |= band[1:, :] != band[:-1, :]
    k = np.where(edge, k * 0.7, k)
    a = np.asarray(img, dtype=float) * np.clip(k, 0, 1.2)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def main() -> None:
    p = argparse.ArgumentParser(description="Demonstration town with buildings and plants")
    p.add_argument("--blocks", type=int, nargs=2, default=[3, 3], metavar=("X", "Y"))
    p.add_argument("--parks", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plan", help="write a top-down layout drawing (no Blender needed)")
    p.add_argument("--render", action="store_true", help="render aerial and top views in Blender")
    p.add_argument("--views", nargs="+", default=["aerial", "top", "street"])
    p.add_argument("--resolution", type=int, default=1600)
    p.add_argument("--engine", default="WORKBENCH", choices=["WORKBENCH", "EEVEE", "CYCLES"])
    p.add_argument("--save-blend", help="also save the scene as a .blend file")
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--workspace", default="workspace")
    args = p.parse_args()

    t0 = time.time()
    town = make_town(TownSettings(blocks=tuple(args.blocks), parks=args.parks, seed=args.seed))
    st = town.stats
    print(f"Layout in {time.time() - t0:.1f} s: {st.get('buildings', 0)} buildings ({st['building_designs']} designs), "
          f"{st['plants']} plants ({st['plant_varieties']} varieties): {st.get('street trees', 0)} street trees, "
          f"{st.get('park trees', 0)} park trees, {st.get('park shrubs', 0)} park shrubs, "
          f"{st.get('courtyard plants', 0)} courtyard plants")
    print(f"{st['instances']} objects, {st['faces_in_scene']:,} faces, {st['extent_m'][0]} x {st['extent_m'][1]} m; "
          f"species {st['species']}")
    if args.plan:
        print(f"Plan view: {plan_view(town, Path(args.plan))}")
    if args.render and not args.stats_only:
        from .scene import render_scene
        t1 = time.time()
        res = render_scene(town.scene(), Path(args.workspace), views=tuple(args.views), resolution=args.resolution,
                           engine=args.engine, run_id=f"town_{args.blocks[0]}x{args.blocks[1]}_{args.seed}",
                           save_blend=args.save_blend)
        s = res.stats
        print(f"Blender: {s['unique_meshes']} unique meshes, {s['objects']} objects, build {s['build_seconds']} s, "
              f"render {s['render_seconds']} s, total {time.time() - t1:.1f} s ({s['blender_version']})")
        for view, path in res.renders.items():
            print(f"   {view}: {path}")


if __name__ == "__main__":
    main()
