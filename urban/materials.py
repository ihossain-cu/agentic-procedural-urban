"""Textured materials for towns: building finishes, plant bark, ground surfaces and per-instance variation.

With CitySpec.materials.style "flat" (the default) none of this runs and a town is exactly as before.
Otherwise:

    buildings   every design gets a pba finish (BuildingSpec.finish): by kind from
                pba.typologies.sample_finish, or the wall material the style names
    plants      textured raw meshes from flora (UVs, bark style by species, leaf noise)
    ground      each polygon gets a "pbr" descriptor by role (streets asphalt, sidewalks paving, lawns
                and country grass, water); its UVs are plan x, y in metres, so nothing more is stored
    terrain     the ground grid and retaining walls get UVs (plan x, y; walls along their face) and "pbr"
    instances   placement "tint" (an RGB offset of a few per cent) and "wear" (added to weathering),
                seeded per instance; Blender stores them on the object, so instances still share meshes

Workbench (plan views, benchmark renders) uses only the flat colours, so it does not change. The LLM
chooses the style and weathering only; every number is here.
"""

from __future__ import annotations

import random

from pba.materials import WEATHERING

STYLES = ("flat", "auto", "brick", "stone", "stucco", "timber")
STYLE_WALL = {"brick": "brick", "stone": "stone", "stucco": "stucco", "timber": "siding"}
KIND_TYPE = {"house": "house", "rowhouse": "townhouse", "commercial": "generic", "civic": "generic", "mall": "mall"}

# ground role -> (pattern, scale_m, roughness, accent shade)
GROUND = {
    "country": ("grass", 1.5, 0.95, 0.8),
    "bank": ("grass", 1.2, 0.95, 0.8),
    "park": ("grass", 1.0, 0.95, 0.8),
    "residential": ("grass", 1.0, 0.95, 0.8),
    "water": ("water", 1.0, 0.05, 1.0),
    "main": ("asphalt", 0.05, 0.85, 0.75),
    "local": ("asphalt", 0.05, 0.85, 0.75),
    "street": ("asphalt", 0.05, 0.85, 0.75),
    "parking": ("asphalt", 0.05, 0.85, 0.75),
    "sidewalk": ("paving", 0.6, 0.8, 0.8),
    "centre": ("paving", 0.4, 0.8, 0.8),
    "mixed": ("paving", 0.4, 0.8, 0.8),
    "retail": ("paving", 0.6, 0.8, 0.8),
    "plaza": ("paving", 0.5, 0.8, 0.8),
    "paving": ("paving", 0.5, 0.8, 0.8),
    "court": ("paving", 0.5, 0.8, 0.8),
    "wall": ("stone", 0.4, 0.9, 0.7),
    "coping": ("stone", 0.5, 0.85, 0.8),
    "quay": ("stone", 0.35, 0.9, 0.75),         # granite setts
    "promenade": ("paving", 0.6, 0.8, 0.85),
    "sand": ("concrete", 0.5, 0.95, 0.9),       # fine grain noise
    "concrete": ("concrete", 0.5, 0.85, 0.85),  # beam bridges
    "rubble": ("stone", 1.4, 0.95, 0.6),        # breakwater armour stone
    "beacon": ("concrete", 0.5, 0.7, 0.9),
    "lantern": ("concrete", 0.5, 0.6, 0.85),
    "deck": ("wood", 0.3, 0.85, 0.75),          # jetty planking
    "post": ("wood", 0.3, 0.9, 0.7),
    # street furniture and boundaries (urban.furniture)
    "metal": ("metal", 0.5, 0.45, 0.8),         # lamp posts, bench frames, bollards
    "railing": ("metal", 0.5, 0.45, 0.8),
    "light": ("glass", 0.5, 0.1, 1.0),          # lantern glass and lamp heads
    "wood": ("wood", 0.25, 0.8, 0.75),          # bench slats, stall counters
    "fence": ("wood", 0.3, 0.85, 0.85),         # painted pickets
    "stone": ("stone", 0.4, 0.9, 0.75),         # fountain, garden walls
    "plinth": ("stone", 0.6, 0.85, 0.8),        # monument
    "leaf": ("leaf", 0.3, 0.9, 0.7),            # hedges
    "canvas": ("none", 1.0, 0.95, 0.9),         # stall awnings
}


def _shade(hex_color: str, k: float) -> str:
    h = hex_color.lstrip("#")
    return "#" + "".join(f"{max(0, min(255, round(int(h[i:i + 2], 16) * k))):02x}" for i in (0, 2, 4))


def ground_pbr(role: str, color: str, weathering: float = 0.0) -> dict | None:
    """The descriptor of a ground surface or terrain material by role; None keeps it a flat colour."""
    entry = GROUND.get(role)
    if entry is None:
        return None
    pattern, scale, rough, shade = entry
    return {"pattern": pattern, "scale_m": scale, "roughness": rough, "metallic": 0.8 if pattern == "metal" else 0.0,
            "accent": _shade(color, shade), "weathering": weathering if pattern == "stone" else 0.0}


def design_finish(kind: str, style: str, weathering: str, rng: random.Random) -> dict:
    """A pba finish for a building design of one kind ("house", "rowhouse", ...)."""
    from pba.typologies import sample_finish

    f = sample_finish(rng, KIND_TYPE.get(kind, "generic"), weathering)
    if style in STYLE_WALL and kind != "mall":
        f["wall"] = STYLE_WALL[style]
    return f


def instance_variation(rng: random.Random) -> dict:
    """Per-instance colour shift and extra wear (small, so a street of one design does not look cloned)."""
    v = rng.uniform(-0.03, 0.03)
    return {"tint": [round(v + rng.uniform(-0.01, 0.01), 3) for _ in range(3)], "wear": round(rng.uniform(-0.1, 0.15), 3)}


def texture_ground(ground: list[dict], weathering: str) -> None:
    """Add "pbr" to ground polygons in place (UVs are implicit: plan x, y in metres)."""
    w = WEATHERING[weathering]
    for g in ground:
        p = ground_pbr(g.get("role", ""), g["color"], w)
        if p is not None:
            g["pbr"] = p


def texture_terrain(meshes: list[dict], weathering: str) -> None:
    """Add UVs and "pbr" to terrain raw meshes (world coordinates) in place."""
    from pba.geometry import Geometry, face_uvs

    w = WEATHERING[weathering]
    for m in meshes:
        if (m.get("source") or {}).get("kind") == "terrain":     # the ground grid: plan x, y, seamless
            m["uvs"] = [[[round(m["verts"][i][0], 2), round(m["verts"][i][1], 2)] for i in f] for f in m["faces"]]
        else:                                                    # walls: along each face, v up
            g = Geometry()
            g.verts, g.faces = [tuple(v) for v in m["verts"]], [tuple(f) for f in m["faces"]]
            m["uvs"] = face_uvs(g, digits=3)
        for mat in m["materials"]:
            p = ground_pbr(mat["role"], mat["color"], w)
            if p is not None:
                mat["pbr"] = p
