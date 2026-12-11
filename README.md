# Agentic Procedural Urban

**Procedural towns and districts built from two independent generators: procedural buildings and procedural plants, placed in one scene and rendered in Blender.**

![Demonstration town, plan view](docs/town_plan.png)

*A 3 × 3 town: 71 buildings from 16 designs and 524 plants from 21 species varieties (288 street trees, 57 park trees, 83 park shrubs, 96 courtyard plants), about 0.6 million faces. Laid out in under a second; plan view drawn without Blender, crowns to scale.*

This project is the third in a series on *inverse procedural modelling* with LLM agents:

| Project | What it generates |
|---|---|
| [agentic-procedural-buildings](https://github.com/ihossain-cu/agentic-procedural-buildings) | Buildings: massing, roofs, facades; agents that rebuild a building from an image |
| [agentic-procedural-plants](https://github.com/ihossain-cu/agentic-procedural-plants) | Trees and shrubs: eight species; agents that rebuild a plant from an image |
| **agentic-procedural-urban** (this repo) | Streets, blocks, parks and the placement of buildings and plants |

The goal is a city hierarchy (city plan → districts → blocks and parcels → buildings and plants) where agents decide the plan and the district parameters, samplers populate the parcels, and landmark buildings use the building agents.

## How it works

**One mesh format for everything** (`urban/meshes.py`). Each object is a plain mesh: vertices, faces, a material per face and the material colours, in metres, base at the origin. Buildings come from the buildings project's pure-Python geometry, plants from the plants project's export module. The urban project needs neither generator's Blender code, and any other generator that produces this format can join a scene.

**One scene, shared meshes** (`urban/scene.py`, `blender/build_scene.py`). A scene is plain JSON: meshes, instances (key, position, rotation, scale), ground polygons (streets, sidewalks, lawns, paths) and optional cameras. On terrain, instances and ground points also carry heights, and the ground mesh and retaining walls come as world-space meshes (see Terrain). Blender writes each mesh once and places every instance as a linked duplicate, so a town of thousands of objects stays light. Views: aerial, top-down, and eye level from the street.

**Planting** (`urban/vegetation.py`):
- **Street trees:** rows on the sidewalks, one species per street as in most cities, evenly spaced and clear of the junctions.
- **Parks and courtyards:** Poisson-disk sampling (Bridson's algorithm), so plants are evenly spread without looking gridded, and never inside a building footprint or on a path. Species are drawn by weight; shrubs fill the gaps between park trees.

**Demonstration town** (`urban/town.py`). A fixed street grid with sidewalks. On every block, buildings stand along each lot edge with their fronts to the street, sliding past corner buildings so none overlap; the blocks nearest the centre become parks with crossing paths. Everything is seeded and reproducible.

## Generated towns

![Four generated towns with buildings and plants](docs/generated_towns.png)

*Four towns from four seeds (0, 3, 5, 6), each generated in under a second: 140–200 buildings (townhouse rows and malls count as one), about 900–1,500 plants, 0.8–1.4 million faces. Plan views drawn without Blender.*

![Close-up of a town centre](docs/generated_centre.png)

| Aerial | Street level | Top-down |
|---|---|---|
| ![Aerial render](docs/render_aerial.png) | ![Street-level render, full-detail plants](docs/render_street_hd.png) | ![Top-down render](docs/render_top.png) |

*Blender renders (Workbench) of town seed 6 in one scene with shared meshes: aerial, eye level on a main road coming into town with full-detail plants and lane markings (about 7 million faces), and top-down.*

*Close-up: terraces and shops built to the street line in the centre and along the main roads, detached houses in gardens further out, a park, street trees on every sidewalk, and the river crossed by a bridge.*

A town is generated in five steps, each a module:

1. **Streets** (`urban/streets.py`): grown like a real town; see below.
2. **Blocks** (`urban/blocks.py`): the land the streets enclose, with sidewalks.
3. **Land use** (`urban/generate.py`): the old centre carries shops and terraces; blocks on a main road near the centre are mixed; the rest is houses in gardens. A few mid-sized blocks, spread apart and off the main roads, become parks; a few large blocks on the main roads outside the centre become shopping; awkward leftovers become plazas; land the river runs through stays green bank.
4. **Lots** (`urban/lots.py`): each block is split recursively along its oriented bounding box, back to back while it is too deep for one row, and only where both pieces keep a street front at least as wide as the buildings need. Lot size and depth follow land use (about 260 m² and 26 m deep in the centre, 480 m² and 28 m for houses), so a residential block holds two rows of houses back to back instead of one row with an empty middle; blocks wider than two rows of lots get a new street down the middle.
5. **Buildings and plants** (`urban/designs.py`, `urban/generate.py`): designs from the buildings project in five kinds (house, rowhouse, commercial, civic, mall) and many sizes. Centre lots are filled with a continuous terrace along the street; house lots take the largest house that fits behind a front garden, facing the street. Trees line both sidewalks of every street (one species per district, another on the main roads), fill the parks with shrubs between them, grow in gardens and along the river banks.

**Building types and shopping.** Every generated town uses the buildings project's building types (`pba.typologies`, buildings 0.3):
- **Houses** have porches, steps, bay windows, and garage or side wings.
- **Terraces:** half the designs are townhouse rows of 3–5 units with party walls and stoops, so one design fills a stretch of street. The other half are single narrow terraced houses with party walls, to fill the gaps.
- **Shopping:** about 4% of built blocks (`TownSpec.retail_share`, default 0.04) become `retail`. These are large blocks (over 3,500 m²), on the main roads where possible, outside the old town.
  - Their lots take a strip mall or a shopping plaza (a U of shop wings facing a courtyard), set back 18 m behind a paved forecourt with two rows of marked parking stalls.
  - Retail uses its own random numbers, so the rest of the land use is what it would be without it.

Commercial buildings in the centre and civic buildings are drawn as before. There are no switches in `CitySpec`: every planned town gets all the types.

![Shopping plazas with parking forecourts](docs/town_shopping.png)

*Plan view of town seed 0 (no Blender): left, a plaza mall behind its forecourt on a main road; right, two strip malls. The plan view draws each building as its bounding rectangle.*

| Town seed | Layout time | Faces | Buildings (houses / terraces / commercial / malls) | before the building types |
|---|---|---|---|---|
| 0 | 0.93 s | 1,033,707 | 53 / 55 / 31 / 3 | 59 / 95 / 24 / 0, 1,068,403 faces |
| 3 | 0.80 s | 1,140,057 | 102 / 49 / 17 / 1 | 109 / 127 / 6 / 0, 1,191,181 faces |
| 5 | 0.87 s | 1,370,424 | 106 / 80 / 17 / 1 | 122 / 88 / 20 / 0, 1,396,063 faces |
| 6 | 0.76 s | 828,568 | 30 / 104 / 33 / 2 | 38 / 146 / 22 / 0, 843,083 faces |

Layout times include building the low-poly plants. A townhouse row counts as one building, so there are fewer "terraces" for the same frontage. The planning-benchmark oracle is unchanged at 75 of 100 towns.

Not yet checked: Blender renders of the new types, and the agent benchmark, which needs an LLM key. The Blender renders below predate the building types. A retail lot that no mall fits stays empty (1–3 per town). Cars, trolleys and signs are not modelled.

**Detail.** Towns are planned with low-poly plants (about 500–1,400 faces each; about 0.8 million faces for a town). For close views and final renders, `--detail full` rebuilds the same plants, same species, varieties, positions and sizes, at full detail (about 4,000–16,000 faces each; about 7 million faces for the same town, still one mesh per variety). Buildings always carry their full facade detail.

```bash
python -m urban.generate --seeds 0 3 5 6 --plan docs/     # plan views
python -m urban.generate --seeds 6 --render --detail full --resolution 2400   # high-detail render
python -m urban.generate --seeds 6 --render                # aerial, top-down and street-level renders in Blender
```

## Terrain

Towns can stand on hills or in a valley instead of on flat ground (`urban/terrain.py`). The default is still flat, and a flat town's scene is identical, byte for byte, to what it was before terrain existed (`tests/test_terrain.py` checks recorded hashes for six towns).

![A hill town and a valley town, plan views with hillshade and 5 m contours](docs/terrain_plans.png)

*Left: hill town (seed 6), with the old centre 11 m above the town's average. Right: valley town (seed 0), where the land rises about 23 m from the river to the ridges. Plan views with hillshade and 5 m contours, drawn without Blender.*

| Aerial (hill town, seed 6) | Street level |
|---|---|
| ![Aerial render of a hill town](docs/terrain_aerial.png) | ![Street-level render, a street climbing into town](docs/terrain_street.png) |

*Blender 5.0 renders (Workbench) of the hill town: the ground mesh under the town, the river in its valley, and a main road climbing into the centre.*

**How the ground is made.** A heightfield on a 6 m grid. It starts as a broad shape for each kind, plus value-noise fBm and a few passes of thermal erosion, and is scaled so the town spans the asked-for relief:

- **rolling:** noise only.
- **hill_town:** a dome on the old centre, or towards `high_ground`.
- **valley:** land rising from the river to ridges beyond the town edge.

The river carves its own valley: a channel under the water, a flat floodplain 1.2 m above it, then the valley side. The water surface follows the ground along the river, smoothed, and never rises downstream.

**How the town sits on it.** Towns on slopes are built in level pieces, and so is this one:

- **Streets** are straight grades between junctions. Junction heights come from a sparse least-squares fit that stays close to the ground and keeps grades low.
- **Sidewalks** are cut into 8 m pieces, each a kerb above the street beside it.
- **Lots** are flat terraces at the height of the street in front of them. A block whose lots differ by less than 1.2 m becomes one terrace.
- **Parks** are tilted planes fitted to their streets.
- **Retaining walls** (one shared mesh) close every step of more than 0.3 m between neighbouring terraces, or between a terrace and a sidewalk.
- **The ground** is then cut and filled to sit 15 cm under every town surface, and it blends back to the natural slope within about 15 m. The river channel keeps its carved shape.
- **Buildings** stand on their lot's terrace. Each plant stands on the surface under it (lot, park or sidewalk), or on the ground mesh.

Buildings and plants are unchanged, so this needs no new version of either generator.

**Format.** All the new scene keys are optional, and flat towns emit none of them:

- `placement.z`.
- Ground points as `[x, y, z]`, with the polygon's `z` used as a layer offset.
- A top-level `terrain` list of world-space raw meshes (the ground grid and the walls), which Blender draws but leaves out of the camera framing.

`urban/scene.py` validates them (mixed 2-D/3-D points and NaN heights are refused) and `blender/build_scene.py` reads them.

| Town seed | Ground | Layout time | Ground and wall faces | Relief (m) | Centre above average (m) | Street grade, median / 90th pct | Streets over 15% | Walls (highest) |
|---|---|---|---|---|---|---|---|---|
| 0 | flat | 1.07 s | – | – | – | – | – | – |
| 0 | rolling | 1.72 s | 62,098 | 20.0 | 1.4 | 1.7% / 5.7% | 0.7% | 293 (5.1 m) |
| 0 | hill_town | 1.44 s | 62,137 | 25.4 | 12.8 | 2.8% / 7.3% | 4.8% | 332 (12.3 m) |
| 0 | valley | 1.34 s | 62,185 | 22.9 | −4.5 | 2.6% / 6.1% | 0% | 380 (6.7 m) |
| 6 | flat | 0.92 s | – | – | – | – | – | – |
| 6 | rolling | 1.12 s | 59,964 | 20.3 | −2.9 | 1.7% / 6.7% | 0.8% | 316 (7.7 m) |
| 6 | hill_town | 1.19 s | 60,010 | 20.3 | 11.1 | 2.6% / 7.6% | 5.5% | 362 (8.5 m) |
| 6 | valley | 1.19 s | 60,012 | 22.6 | −6.2 | 2.4% / 5.2% | 0% | 364 (8.8 m) |

*Moderate relief (20 m), low-poly plants, one process (seeds 3 and 5 are similar). The terrain adds about 0.1–0.6 s per town (timings vary by about ±0.3 s between runs on this machine) and about 60,000 faces, or 5–7% of a town's 0.8–1.4 million. Buildings and plants keep their shared meshes.*

```bash
python -m urban.generate --seeds 6 --terrain hill_town --plan hill.png         # plan view with hillshade
python -m urban.generate --seeds 0 --terrain valley --relief steep --render     # Blender renders
```

In a city specification: `CitySpec(terrain=Terrain(kind="hill_town", relief="moderate", high_ground="north"))`. The planner picks only the kind, the relief (gentle, moderate or steep: about 8, 20 or 45 m) and the direction of the hill top. Code turns these into numbers. Generation statistics report the measurements in the table above.

Limitations, stated plainly:

- **Streets ignore the slope.** The street plan is still grown without knowing the height, so on a hill about 5% of streets are steeper than 15%. Slope-aware street growth is the next step.
- **Tall walls.** Back-to-back lots facing streets at different heights can meet at retaining walls up to about 12 m.
- **The critic doesn't see terrain yet.** The planner prompt maps "hill town", "valley" and "rolling hills" to terrain, but the critic gets no terrain notes yet.
- **Not yet built:** coastal towns, vegetation that responds to slope and moisture (moisture is computed but not used yet), and countryside woodland.
- **Workbench only.** The renders above are Workbench. Eevee and Cycles read the same scene but were not checked.

## City specifications and the MCP server

A town can be asked for in planner's terms (`urban/spec.py`), which is what the agents will write:

```python
from urban.spec import CitySpec, District
spec = CitySpec(name="riverside market town", radius=500, old_town_size=0.26,
                districts=[District(direction="south", character="planned_grid")])
```

![A town generated from that specification](docs/spec_example.png)

*The town the agents planned for "a riverside market town with a medieval core and a planned grid suburb to the south" (specification above, after two critic revisions): an irregular old centre, a planned grid of rectangular blocks to the south, and the river crossed by two main roads.*

The specification sets size, number of main roads, old-town size, the character of the district in each compass direction (old town, suburb or planned grid), the river (course, width, distance from the centre), block size and the share of parks. Fields have ranges and descriptions, and validation errors are written for an LLM to fix.

**Measurements** (`urban/measure.py`) read the generated town back: for each district, the share of right-angle junctions and the block size relative to the usual street spacing; the river and its bridges; main roads; parks. `compare_to_spec` turns them into plain-language notes where the town differs from what was asked, such as *"The south district was asked to be a planned grid but does not read as one (18% right-angle junctions; a grid has 27% or more)."* Thresholds are calibrated on generated towns: on towns not used for calibration, a district built as asked gets a note in 0–11% of cases, and a grid asked for as an old town (or the reverse) is caught in 89–100%. A requested district with fewer than six blocks beyond the old town is reported as too small to read, with the likely causes (the river, the main roads or a large old town) for the critic to act on. Old towns and suburbs differ only a little in the generator (suburbs have somewhat larger blocks), so only clear misses between those two are reported. Districts the specification does not mention are organic, and one that still reads clearly as a grid is reported too, since it would draw the eye from the requested districts.

**MCP server** (`python -m urban.mcp_server`):

| Tool | Kind | Purpose |
|---|---|---|
| `get_city_schema`, `validate_city` | read-only | Specification schema; check a specification |
| `generate_city` | sandboxed | Generate a town: plan view, statistics, measurements, notes against the specification |
| `render_city` | sandboxed | Aerial, top-down and street-level renders in Blender |
| `export_city` | destructive | Save the town as `.blend` and JSON (agents ask a human first) |

## Planning agents

```mermaid
flowchart LR
    D[Description] --> P[Planner]
    P --> G[generate_city]
    G --> C[Critic]
    C -->|revise| G
    C -->|fits| H{Human approval}
    H -->|yes| R[render_city + export_city]
```

`python -m urban.agent.cli --prompt "a riverside market town with a medieval core and a planned grid suburb to the south"`

- **Planner (LLM):** turns the description into a city specification. The prompt maps planners' words to fields: "medieval core" to an old-town district, "planned extension" to a grid, "market town" to a radius, a river "south of the centre" to its course.
- **Generate (MCP):** builds the town and returns the plan view, measurements and notes.
- **Critic (LLM, vision):** sees the plan view, the specification, the measurements per district and the notes, and either accepts the town or returns a revised specification. Its prompt lists revision strategies in order: move the river or a district before touching the random seed.
- **Guards:** a revision that fits worse (more notes) is reverted, and the critic continues from the best specification and is told why; a critic that declares a match while notes remain is sent back once; invalid model output is returned with the validation error for repair; revisions are capped (3 by default).
- **Human approval** before the only destructive step: rendering and exporting the `.blend` and JSON.

The agents use the MCP server only, never the generator's code directly. Tests drive the whole loop with scripted models, both against a stand-in server with known outcomes and end to end against the real server.

## Benchmark

`urban/benchmark.py` holds 20 descriptions, each with the points a correct specification must get: river or none (and its course or width where stated), town size, number of main roads, block size, parks, old-town size, and each district's direction and character, with no districts that were not asked for. For example, *"a nineteenth-century railway town: planned grids to the north and to the south of a small old core"* must give grids north and south and an old town no larger than 0.3.

For each description and configuration it records:

- **planner score**: the share of intended points the planner's specification gets right;
- **final score**: the same for the specification the session ends with;
- **intent met**: whether the final *town* fits the intended specification, by the same measurements the critic sees (each intended district, in the right direction, readable as the right character; river and its course; roads; parks; no stray grids);
- critic rounds, reverts, repairs and time.

Configurations: `full` (planner and critic, up to three revisions) and `planner_only` (no critic). The **oracle** generates each description's reference specification over several seeds: it meets the intent in 75% of towns (100 towns, 5 seeds), which is the ceiling for a planner without a critic. The rest are towns where the river, the main roads or chance squeeze a requested district, which is the critic's job.

### Results (gpt-5.6-luna, 20 descriptions)

| Configuration | Planner score | Final score | Intent met | Critic rounds | Time per town |
|---|---|---|---|---|---|
| planner only | 1.00 | 1.00 | 60% (12/20) | – | 4 s |
| **planner + critic** | 1.00 | 1.00 | **100% (20/20)** | 0.5 | 8 s |
| oracle (reference specification, no LLM) | 1.00 | 1.00 | 75% (of 100 towns) | – | – |

- **The planner reads descriptions correctly.** Every intended point was right in all 20 specifications: rivers and their courses, sizes, roads, block sizes, parks, and each district's direction and character, including "medieval core" as the old town at the centre rather than a district. (Scores are after one change to the benchmark: the first version counted any district that was not asked for as a miss, which marked down three reasonable readings, such as old-town districts all round for "winding lanes all round its little centre". Only an unrequested grid now counts.)
- **The critic closes the gap between a correct specification and a town that shows it.** Without it, 8 of 20 towns had a requested district squeezed too small to read by the river, the main roads or the old town, even though the specification was right. With it, all 20 were fixed, in one or two revisions, mostly by enlarging the town or moving the river. No revision made a town worse.
- **Caveat:** the critic is guided by the same measurements that judge intent, so 100% shows that it acts on them well, not that the towns would satisfy a human reader in every case. A human rating of the plan views would be the stronger test; the plan views of every run are kept in `workspace/runs/`. One run per description; LLM output varies between runs. Per-description results: [`docs/results/benchmark_run1.csv`](docs/results/benchmark_run1.csv).

```bash
python -m urban.benchmark oracle --seeds 5                      # the ceiling, no LLM
python -m urban.benchmark run --configs full planner_only       # 20 descriptions x 2 configs
python -m urban.benchmark report eval/results/results.csv
```

### Street networks

![Four generated towns: street networks and blocks](docs/districts.png)

*Four towns from four seeds: street networks and the blocks they enclose (plan views, no Blender). Grey: streets and main roads; beige: buildable land; pale green: river banks.*

Real towns are not grids. The street generator (`urban/streets.py`) grows a town the way towns grow:

- **Main roads** leave the old centre towards the countryside and bend as they go. A river crosses the town beside the centre; main roads bridge it squarely and never run along the bank.
- **Side streets grow** outwards from the main roads and from each other. They continue, branch, end in **T-junctions** where they meet another street, or join a nearby junction; sharp angles and streets crowding a parallel street are refused.
- **Districts differ.** The sectors between main roads each get a *regularity*: an old town with short, bending streets, uneven branches and small blocks; a grown suburb with larger blocks; or a planned extension, laid out at once from the edge of the old town as a grid of rectangular blocks aligned with its main road, cut by the river and the town edge, before the organic districts grow around it. A requested district gets a whole sector centred on its direction.
- **Large blocks are split** by a new street across the middle, at an uneven angle in organic districts and along the grid in planned ones, the way big plots get divided as a town densifies.

The streets form a planar graph, and the blocks are its faces (`urban/blocks.py`), inset by half the street width for the sidewalk and again for the buildable land. Faces too small, thin or sharp to build on become small plazas; faces the river runs through stay green banks.

```bash
python -m urban.district --seeds 0 3 5 6 --plan docs/       # plan views of four towns
python -m urban.district --seeds 7 --regularity --plan t.png  # tint blocks by district regularity
```

## Quick start

Requires Python 3.10+ and, for rendering, Blender 4.x or 5.x (`blender` on your PATH, or `BLENDER_PATH`).

```bash
git clone https://github.com/ihossain-cu/agentic-procedural-urban && cd agentic-procedural-urban
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # installs both generators from GitHub, pinned to tested commits

pytest -q                                  # layout, scene format and runner tests; no Blender needed
python -m urban.town --plan town_plan.png  # lay out a town and draw its plan, no Blender
python -m urban.town --render              # aerial, top-down and street-level renders in Blender
python -m urban.town --blocks 6 5 --parks 3 --render    # a bigger town
python -m urban.generate --seeds 6 --render               # a generated town in Blender
cp .env.example .env                                      # add OPENAI_API_KEY and URBAN_MODEL
python -m urban.agent.cli --prompt "a market town on a river with a planned grid to the south" --export-name market_town
python -m urban.agent.cli --prompt "..." --export-name market_town_hd --detail full   # high-detail render and export
python -m urban.town --render --save-blend town.blend   # keep the scene to explore in Blender
```

`requirements.txt` pins buildings 0.3.0 and plants 0.5.0 to the commits these tests ran against; `tests/test_versions.py` fails with a plain message if another version is installed. To move a pin, change the commit hash and the version in that test together, then run `pytest -q`.

To develop alongside the two generators, clone all three repositories into the same folder and install them in editable mode instead:

```bash
pip install -e ../agentic-procedural-buildings -e ../agentic-procedural-plants -e .
```

Using the pieces directly:

```python
from urban.town import TownSettings, make_town, plan_view
from urban.scene import render_scene

town = make_town(TownSettings(blocks=(4, 3), parks=2, seed=7))
plan_view(town, "plan.png")
render_scene(town.scene(), views=("aerial", "street"))
```

## Project layout

```
urban/meshes.py        buildings (pba) and plants (flora) as plain meshes
urban/scene.py         scene format and validation, headless Blender runner
urban/vegetation.py    street-tree rows, Poisson-disk planting, species selection
urban/town.py          demonstration town on a street grid, plan view, command line
urban/geom2d.py        2-D geometry in plain Python: segments, polygons, insets, clipping
urban/streets.py       street networks grown like real towns: main roads, river, side streets, districts
urban/blocks.py        blocks as faces of the street graph; sidewalks and buildable land
urban/district.py      street networks and blocks only: command line and plan view
urban/lots.py          lots: recursive splitting with street frontage; fitting footprints
urban/terrain.py       heightfield (noise, erosion, river valley, moisture) and the town fitted onto it
urban/designs.py       building designs per kind (house, rowhouse, commercial, civic, mall) via the buildings project
urban/generate.py      the whole town: land use, lots, buildings, plants, ground, cameras; command line
urban/spec.py          city specification (Pydantic) and its mapping to generator settings
urban/measure.py       district measurements and notes against the specification
urban/mcp_server.py    MCP server: schema, validation, generation, rendering, export
urban/agent/           LangGraph planner and critic agents, CLI
urban/benchmark.py     planning benchmark: 20 descriptions, scores, oracle, report
blender/build_scene.py writes the meshes, ground and instances in Blender and renders the views
tests/                 placement, town layout, streets, blocks, mesh format, scene validation, runner
```

## Roadmap

- **District generator (done):** grown street networks, blocks, land use, lots, buildings and plants.
- **More variety:** hills and terrain, a market square, industrial edges, larger cities with several historic cores.
- **City specification:** extent, river, main roads and districts, each with a street pattern, block size and land-use mix.
- **City specifications, measurements and MCP server (done).**
- **Planning agents (done):** planner and critic with measured notes, revert and approval guards.
- **Benchmark (done):** with the critic, 20 of 20 descriptions produce a town that measures as intended, against 12 of 20 for the planner alone.
- **Terrain (step 1 done):** hill towns, valleys and rolling ground, with graded streets, terraces and retaining walls. Next: slope-aware streets, coastal towns, vegetation by slope and moisture.
- **Next:** human ratings of plan views as an independent check; more district kinds (industrial edges, market squares); larger cities with several historic cores.
- **Measurement and evaluation:** street-graph and block statistics from top-down maps, and a synthetic district benchmark, following the benchmarks of the two generator projects.
