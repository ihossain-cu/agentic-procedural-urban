"""Meshes from the two generators, in one plain format.

Every object in an urban scene is a RAW MESH: vertices, faces, a material index per face and the
material list (role and colour), in metres, with the object's base at the origin and +z up. The urban
project therefore needs neither generator's Blender code, only their pure-Python geometry:

    buildings  agentic-procedural-buildings  (package pba)    building_mesh(spec)
    plants     agentic-procedural-plants     (package flora)  plant_meshes({"oak": 3})
"""

from __future__ import annotations

def building_mesh(spec) -> dict:
    """A pba BuildingSpec as a raw mesh. The building's front (street side) faces -y. A spec with a
    finish also gets "uvs" and "pbr" material descriptors (pba >= 0.4, pba.export)."""
    from pba.export import raw_mesh

    m = raw_mesh(spec)
    m["source"] = {"generator": "pba", "kind": "building"}
    return m


def plant_meshes(species: dict[str, int], seed: int = 0, detail: str = "lowpoly", textured: bool = False,
                 season: str | None = None) -> dict[str, dict]:
    """Varieties of each species as raw meshes: {"oak_0": mesh, "oak_1": mesh, ...}. detail is "lowpoly"
    (about 500-1,400 faces a plant, for whole towns) or "full" (about 4,000-16,000, for close views and
    final renders). The same seed gives the same plants at either detail. textured adds UVs and bark and
    leaf material descriptors (flora >= 0.6); the geometry is the same. season (flora >= 0.7): the same
    varieties in spring, summer, autumn or winter; None as before."""
    try:
        from flora.export import catalog, raw_mesh
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("plants need agentic-procedural-plants: pip install -e ../agentic-procedural-plants") from e
    out = {}
    extra = {} if season is None else {"season": season}          # older flora has no seasons
    for key, spec in catalog(species, seed=seed, detail=detail, **extra).items():
        m = raw_mesh(spec, textured=textured) if textured else raw_mesh(spec)
        m["source"] = {**m["source"], "kind": "plant"}
        out[key] = m
    return out


HEDGE_LENGTHS = tuple(round(1.0 + 0.25 * k, 2) for k in range(13))    # 1.0 to 4.0 m


def hedge_meshes(height: float, depth: float, profile: str = "box", seed: int = 0, detail: str = "lowpoly",
                 textured: bool = False, season: str | None = None) -> dict[str, dict]:
    """Clipped hedges from flora (>= 0.7) in HEDGE_LENGTHS, keyed "hedge_<length>": one shared mesh per
    length, so a town's garden hedges are instances of 13 small meshes. The hedge runs along local +x from
    -length/2 to +length/2."""
    try:
        from flora.export import raw_mesh
        from flora.spec import preset
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("plant hedges need agentic-procedural-plants >= 0.7") from e
    out = {}
    for L in HEDGE_LENGTHS:
        spec = preset("box_hedge", height=height, crown_width_ratio=depth / height, seed=seed, detail=detail,
                      hedge={"length": L, "profile": profile}, **({"season": season} if season else {}))
        m = raw_mesh(spec, textured=textured) if textured else raw_mesh(spec)
        m["source"] = {**m["source"], "kind": "hedge"}
        out[f"hedge_{L:.2f}"] = m
    return out


def material_color(mesh: dict, role: str, default: str = "#888888") -> str:
    return next((m["color"] for m in mesh["materials"] if m["role"] == role), default)
