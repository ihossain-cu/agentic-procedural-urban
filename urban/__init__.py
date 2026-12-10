"""Agentic procedural urban environments.

Cities built from two independent generators: buildings from agentic-procedural-buildings (pba) and
plants from agentic-procedural-plants (flora). Both become plain meshes (urban.meshes) placed in one
scene (urban.scene) and rendered in one Blender process, with identical objects sharing a mesh.

    urban/meshes.py      buildings and plants as raw meshes
    urban/scene.py       scene format, validation, headless Blender rendering
    urban/vegetation.py  street-tree rows, Poisson-disk park and courtyard planting
    urban/town.py        demonstration town on a fixed street grid, plan view

Planned:
    urban/spec.py        CitySpec: extent, river, main roads, districts (street pattern, block size,
                         land-use mix), building types per land use
    urban/streets.py     street network as a planar graph (grid, radial, organic patterns)
    urban/blocks.py      blocks = faces of the street graph; parcel subdivision
    urban/populate.py    buildings on parcels, plants on streets, parks and yards
    urban/agent/         city planner and district agents (LangGraph + MCP), landmark buildings via pba.agent
"""
