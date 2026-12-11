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


def plant_meshes(species: dict[str, int], seed: int = 0, detail: str = "lowpoly", textured: bool = False) -> dict[str, dict]:
    """Varieties of each species as raw meshes: {"oak_0": mesh, "oak_1": mesh, ...}. detail is "lowpoly"
    (about 500-1,400 faces a plant, for whole towns) or "full" (about 4,000-16,000, for close views and
    final renders). The same seed gives the same plants at either detail. textured adds UVs and bark and
    leaf material descriptors (flora >= 0.6); the geometry is the same."""
    try:
        from flora.export import catalog, raw_mesh
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("plants need agentic-procedural-plants: pip install -e ../agentic-procedural-plants") from e
    out = {}
    for key, spec in catalog(species, seed=seed, detail=detail).items():
        m = raw_mesh(spec, textured=textured) if textured else raw_mesh(spec)
        m["source"] = {**m["source"], "kind": "plant"}
        out[key] = m
    return out


def material_color(mesh: dict, role: str, default: str = "#888888") -> str:
    return next((m["color"] for m in mesh["materials"] if m["role"] == role), default)
