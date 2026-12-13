# Agentic Procedural Urban

**Procedural towns for Blender, planned by LLM agents from a one-line description.**

Streets grow organically or as grids, then blocks, land use, lots, buildings and plants follow. The buildings come from [agentic-procedural-buildings](https://github.com/ihossain-cu/agentic-procedural-buildings) and the plants from [agentic-procedural-plants](https://github.com/ihossain-cu/agentic-procedural-plants). A planner and a critic, working through an MCP server, turn a description into a city specification and check the generated town against it with measurements.

![Four generated towns with buildings and plants](docs/generated_towns.png)

*Four towns from four seeds, each laid out in under a second: 140–200 buildings, about 900–1,500 plants, 0.8–1.4 million faces. Plan views, drawn without Blender.*

| Aerial | Street level | Top-down |
|---|---|---|
| ![Aerial render](docs/render_aerial.png) | ![Street-level render, full-detail plants](docs/render_street_hd.png) | ![Top-down render](docs/render_top.png) |

*Town seed 6 in Blender (Workbench), one scene with shared meshes. The street view uses full-detail plants (about 7 million faces).*

## Features

- **Streets that grow like a town's.** Main roads leave the old centre and bend, side streets branch and end in T-junctions, and districts range from an old town of short bending streets to planned grids. A river crosses the town with bridges.
- **Land use, lots and buildings.** Terraces and shops in the centre, mixed blocks on the main roads, houses in gardens further out, parks, and shopping plazas with parking forecourts. Buildings are houses, townhouse rows, shops, civic buildings and malls, with fronts to the street.
- **Planting.** Street trees (one species per street), Poisson-disk parks and gardens, river banks, and planting palettes (temperate, flowering, orchard, mediterranean, alpine) in any season.
- **Terrain.** Rolling ground, hill towns, valleys and coasts. Streets steer to hold their grade, lots become terraces with retaining walls, plants are chosen by moisture and slope, and woodland can cover the countryside.
- **Waterfronts and bridges.** A quay, a promenade with a beach, or a harbour with a breakwater and jetties; plain, beam or stone arch bridges.
- **Street furniture and squares.** Lamps, benches, bollards, garden walls, hedges, fences and park railings, and a main square with a fountain, a monument or a market.
- **Materials.** Brick, stone, stucco and timber towns with weathering and per-instance variation in Eevee and Cycles. Plan views and measurement renders stay flat-coloured.
- **Fly-through video** along a main road into the centre.

Every feature is optional and off by default: a town with the default settings has the same scene JSON, byte for byte, as before the feature existed, which tests check against recorded hashes.

| Hill town and valley town | Coastal town and steep hill town |
|---|---|
| ![A hill town and a valley town, plan views with hillshade and 5 m contours](docs/terrain_plans.png) | ![A coastal town and a steep hill town, Blender renders](docs/terrain_step2.png) |
| **No waterfront, a quay and a promenade** | **Harbour basins** |
| ![The same coastal town with no waterfront, a quay and a promenade](docs/waterfront_plans.png) | ![Harbour basins in two coastal towns](docs/harbour_plans.png) |
| **Street furniture and squares** | **The same street in five plantings** |
| ![Street furniture and squares](docs/streetscape.png) | ![The same street in five plantings](docs/planting_street.png) |

![The same street: flat colours in Workbench, flat colours in Cycles, textured in Cycles](docs/materials_street.png)

*Left to right: Workbench (as every plan view and benchmark render), Cycles with flat colours, Cycles with materials.*

| Flat town | Hill town | Valley town |
|---|---|---|
| [![Fly-through of a flat town](docs/flythrough/town_flat_seed0.gif)](docs/flythrough/town_flat_seed0.mp4) | [![Fly-through of a hill town](docs/flythrough/town_hill_seed6.gif)](docs/flythrough/town_hill_seed6.mp4) | [![Fly-through of a valley town](docs/flythrough/town_valley_seed4.gif)](docs/flythrough/town_valley_seed4.mp4) |

*12 s fly-throughs with full-detail plants, rendered in Eevee on an RTX 3090 in about 80 s each. Click a preview for the video.*

## How it works

A town is generated in five steps, each a pure-Python module:

1. **Streets** (`urban/streets.py`), grown on the terrain when there is one.
2. **Blocks** (`urban/blocks.py`): the faces of the street graph, with sidewalks.
3. **Land use** (`urban/generate.py`): centre, mixed, houses, parks, shopping, plazas and river banks.
4. **Lots** (`urban/lots.py`): blocks split recursively, keeping a street front on every lot.
5. **Buildings and plants** (`urban/designs.py`, `urban/vegetation.py`): designs from the buildings project, plants from the plants project.

**One scene format.** A scene is plain JSON: shared raw meshes (vertices, faces, a material per face, colours), instances (position, rotation, scale), ground polygons and cameras. Blender writes each mesh once and places every instance as a linked duplicate, so a town of thousands of objects stays light.

**Agents.** The LLM picks the semantics: district characters and directions, the river, terrain kind and relief, waterfront, palettes and furniture. Code turns those words into numbers.

```mermaid
flowchart LR
    D[Description] --> P[Planner]
    P --> G[generate_city]
    G --> C[Critic]
    C -->|revise| G
    C -->|fits| H{Human approval}
    H -->|yes| R[render_city + export_city]
```

`generate_city` returns the plan view, measurements and plain-language notes where the town differs from the specification, such as *"The south district was asked to be a planned grid but does not read as one (18% right-angle junctions; a grid has 27% or more)."* A revision that fits worse is reverted, and revisions are capped at three.

## Example

```bash
python -m urban.agent.cli --prompt "a riverside market town with a medieval core and a planned grid suburb to the south"
```

The specification the session ended with, after two critic revisions:

```python
CitySpec(name="riverside market town", radius=500, old_town_size=0.26,
         districts=[District(direction="south", character="planned_grid")])
```

![A town generated from that specification](docs/spec_example.png)

*The result: an irregular old centre, a planned grid of rectangular blocks to the south, and the river crossed by two main roads.*

The other features are set in the same specification:

```python
from urban.spec import CitySpec, Terrain, Waterfront, Streetscape, Planting, to_town_spec
from urban.generate import make_generated_town
from urban.town import plan_view

spec = CitySpec(name="harbour town",
                terrain=Terrain(kind="coastal", coast="south"),
                waterfront=Waterfront(kind="harbour"),
                streetscape=Streetscape(furniture="full", square="fountain"),
                planting=Planting(palette="mediterranean"))
town, parts = make_generated_town(to_town_spec(spec))    # about 2 s, including the plant meshes
plan_view(town, "harbour_town.png")
```

## Results

**Planning benchmark** (`urban/benchmark.py`): 20 town descriptions, each with the points a correct specification must get, and an *intent met* check that measures the generated town. `gpt-5.6-luna`, two runs:

| Configuration | Specification points right | Town meets the intent |
|---|---|---|
| Planner only | 100% | 60% (run 1), 80% (run 2) |
| **Planner + critic** | 100% | **100% in both runs** (0.3–0.5 revisions per town, 8–10 s) |
| Oracle (reference specification, 100 towns) | 100% | 75% |

The planner reads descriptions correctly. The critic closes the gap between a correct specification and a town that shows it: without it, a requested district is often squeezed too small to read by the river, the main roads or the old town. The critic is guided by the same measurements that judge intent, so 100% shows that it acts on them well, not that a human would accept every town.

**Terrain and waterfront descriptions** (8 more, such as *"a fishing port on the west coast with a harbour, where a river crossed by old stone bridges reaches the sea"*): planner only and planner + critic both meet the intent in 8 of 8. These cases are easy and do not yet test the critic.

**Measurements the critic relies on**, checked on held-out towns:

- **Districts:** a district built as asked gets a false note in 0–11% of towns, and a grid asked for as an old town (or the reverse) is caught in 89–100%.
- **Terrain:** 0 of 132 towns made as asked get a false note, and 131 of 132 made from a different request are caught.
- **Steering streets on slopes:** on steep hills the share of streets steeper than 15% falls from 10–16% to 2.5–3%.

**Cost.** A town lays out in about 0.5–1.5 s with low-poly plants. Terrain adds about 60,000 faces and up to 0.7 s, street furniture about 15,000 faces and 0.1 s. Woodland doubles or triples the face count, which is why it is off by default.

## Quick start

Requires Python 3.10+ and, for rendering, Blender 4.x or 5.x (`blender` on your PATH, or `BLENDER_PATH`).

```bash
git clone https://github.com/ihossain-cu/agentic-procedural-urban && cd agentic-procedural-urban
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # installs both generators from GitHub, pinned to tested commits

pytest -q                                  # no Blender needed
python -m urban.generate --seeds 0 3 5 6 --plan docs/                          # plan views
python -m urban.generate --seeds 6 --render                                     # aerial, top-down and street renders
python -m urban.generate --seeds 6 --render --detail full --resolution 2400    # full-detail plants
python -m urban.generate --seeds 6 --terrain hill_town --relief steep --plan hill.png
python -m urban.generate --seeds 0 --terrain coastal --coast south --waterfront harbour --bridges arch --plan coast.png
python -m urban.generate --seeds 0 --detail full --flythrough --engine EEVEE   # fly-through video
```

Agents and benchmark (add `OPENAI_API_KEY` and `URBAN_MODEL` to `.env`):

```bash
python -m urban.agent.cli --prompt "a market town on a river with a planned grid to the south" --export-name market_town
python -m urban.benchmark oracle --seeds 5                      # the ceiling, no LLM
python -m urban.benchmark run --configs full planner_only       # 20 descriptions x 2 configurations
python -m urban.benchmark run --group terrain                   # the 8 terrain descriptions
```

**MCP server** (`python -m urban.mcp_server`): `get_city_schema` and `validate_city` (read-only), `generate_city` and `render_city` (sandboxed), `export_city` (destructive, needs human approval).

**Versions.** `requirements.txt` pins buildings 0.8 and plants 0.7 to tested commits, and `tests/test_versions.py` fails with a plain message if another version is installed. To develop alongside the two generators, clone all three repositories into one folder and install them in editable mode:

```bash
pip install -e ../agentic-procedural-buildings -e ../agentic-procedural-plants -e .
```

## History

| Step | What was added |
|---|---|
| District generator | Grown street networks, blocks, land use, lots, buildings and plants |
| Specifications, agents and benchmark | `CitySpec`, measurements and notes, MCP server, planner and critic, 20-description benchmark |
| Building types | Houses, townhouse rows and malls; shopping plazas with parking forecourts |
| Terrain | Hill towns, valleys, rolling ground and coasts; slope-steered and graded streets, terraces, walls, habitat planting, woodland, terrain measurements and benchmark cases |
| Waterfronts | Quay, promenade and harbour; beam and arch bridges; waterfront measurements |
| Materials | Building finishes, textured plants and ground, per-instance tint and wear |
| Street furniture and squares | Lamps, benches, bollards, boundaries and the main square |
| Planting palettes and seasons | Five palettes, seasons and plant hedges (needs plants 0.7) |
| Fly-through and street surface | Fly-through video; streets and junctions joined in one smooth surface on terrain |

Each step's full notes, with measurements, cost tables and limitations, are in [docs/DETAILS.md](docs/DETAILS.md).

## Project layout

```
urban/streets.py, blocks.py, lots.py   street networks, blocks, lots
urban/generate.py      the whole town: land use, buildings, plants, ground, cameras; command line
urban/designs.py       building designs per kind, from the buildings project
urban/vegetation.py    street trees, Poisson-disk planting, palettes and habitat weights
urban/terrain.py       heightfield, river valley, moisture, and the town fitted onto it
urban/waterfront.py, harbour.py, bridges.py   shoreline, quays, promenades, harbours and bridges
urban/furniture.py     street furniture, garden boundaries and the main square
urban/flythrough.py    fly-through camera path
urban/meshes.py        buildings and plants as raw meshes
urban/scene.py         scene format, validation and Blender runner
urban/spec.py          city specification (Pydantic) and its mapping to generator settings
urban/measure.py       district, terrain and waterfront measurements; notes against the specification
urban/mcp_server.py    MCP server
urban/agent/           LangGraph planner and critic, command line
urban/benchmark.py     planning benchmark: 20 town and 8 terrain descriptions, oracle, report
blender/build_scene.py writes meshes, ground and instances in Blender; renders views and the fly-through
```

## Limitations and next steps

- **Intent is judged by measurement.** A human rating of the plan views would be a stronger test. The terrain descriptions do not yet test the critic; harder cases would combine terrain with districts.
- **Terrain:** a few retaining walls reach 20 m where a lot on high ground meets a road dropping to a bridge, and on steep coasts the quay can stand 11 m above the sea.
- **Simple forms:** bridges have no cutwaters or railings, a harbour always has one basin of the same shape, and there is one square per town with no paths across parks or squares.
- **Renders:** the figures are mostly Workbench. Eevee and Cycles were checked on crops, fly-throughs and the materials street, not on every feature.
- **Next:** more district kinds (industrial edges, market squares), larger cities with several historic cores, and human ratings of plan views.
