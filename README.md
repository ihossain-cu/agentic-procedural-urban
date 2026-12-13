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

Towns can stand on hills, in a valley or on a coast instead of on flat ground (`urban/terrain.py`). The default is still flat, and a flat town's scene is identical, byte for byte, to what it was before terrain existed (`tests/test_terrain.py` checks recorded hashes for six towns).

![A hill town and a valley town, plan views with hillshade and 5 m contours](docs/terrain_plans.png)

*Left: hill town (seed 6), with the old centre 11 m above the town's average. Right: valley town (seed 0), where the land rises about 23 m from the river to the ridges. Plan views with hillshade and 5 m contours, drawn without Blender. Moderate relief, streets steering on the slope.*

| Aerial (hill town, seed 6) | Street level |
|---|---|
| ![Aerial render of a hill town](docs/terrain_aerial.png) | ![Street-level render, a street climbing into town](docs/terrain_street.png) |

*Blender 5.0 renders (Workbench) of the hill town: the ground mesh under the town, the river in its valley, and a main road climbing into the centre.*

**How the ground is made.** A heightfield on a 6 m grid. It starts as a broad shape for each kind, plus value-noise fBm and a few passes of thermal erosion, and is scaled so the town spans the asked-for relief:

- **rolling:** noise only.
- **hill_town:** a dome on the old centre, or towards `high_ground`.
- **valley:** land rising from the river to ridges beyond the town edge.
- **coastal:** the sea on the `coast` side, with a shore about 0.45 of the radius from the centre and land rising inland. A sea surface at 0 m covers the whole extent, and the land hides it where it is higher.

The river carves its own valley: a channel under the water, a flat floodplain 1.2 m above it, then the valley side. The water surface follows the ground along the river, smoothed, and never rises downstream. In a coastal town it meets the sea at sea level.

**Streets follow the slope.** The ground is made before the streets, from the same centre, edge and river, and the street generator sees it (`grow_streets(settings, terrain)`):

- **Main roads** bend up to about 60° off their direction to stay under a 7% grade, the way roads climb a hillside.
- **Side streets** in organic districts turn by up to 60° to stay under 10%. A street that can't do that, or a joining or infill street steeper than 16%, is not built.
- **Planned grids** on a slope turn to the contours, so the closely spaced streets run level and the others climb.
- **Coastal towns:** streets stay on land at least 1 m above the sea, and main roads end at the shore.

`TerrainSettings.slope_aware=False` grows the streets as on flat ground, which is used for the comparison below. Flat towns take none of these paths, so their streets are unchanged.

**How the town sits on it.** Towns on slopes are built in level pieces, and so is this one:

- **Streets** are straight grades between junctions. Junction heights come from a sparse least-squares fit that stays close to the ground and keeps grades low.
- **One street surface.** Streets, junctions, centre lines and sidewalks take their heights from one smooth surface over the street network (`TownGround.surface_z`): at each point, the graded centre-line heights of the streets nearby, blended by distance (Gaussian, 6 m). Along a street away from junctions it is exactly that street's ramp. Round a junction the streets' grades blend, so streets that meet at different grades join without steps. Streets are cut into pieces of about 4 m, and each junction is a fan of 12 triangles and a ring of 12 quads, all with their corners on that surface.
- **Sidewalks** are cut into 8 m pieces, each a kerb above the street beside it.
- **Lots** are flat terraces at the height of the street in front of them. A block whose lots differ by less than 1.2 m becomes one terrace.
- **Parks** are tilted planes fitted to their streets.
- **Retaining walls** (one shared mesh) close every step of more than 0.3 m between neighbouring terraces, or between a terrace and a sidewalk.
- **The ground** is then cut and filled to sit 15 cm under every town surface, and it blends back to the natural slope within about 15 m. The river channel keeps its carved shape.

![Junctions on the hill town before and after the street surface](docs/terrain_junctions.png)

*Junctions in the hill town (seed 6) at eye level, before and after the street surface (Blender 5.3.1 Workbench, the `bpy` module in the container). Before, each street was one planar slab and each junction a flat disc, and where streets of different grades met they crossed as separate slabs with ledges. After, they meet as one surface. The ledge left of centre in the top row is the edge of the street where it is raised on a bank beside the river: the ground falls away there.*

Where street pieces and junction pads overlap (points every 1.5 m within 24 m of every junction of the hill town, seed 6), their heights differed by 0.13 m at the median, 0.74 m at the 95th percentile and up to 2.6 m before; now by 0.004 m at the median, 0.024 m at the 95th percentile and 0.18 m at most. Junction heights, street grades, walls and every terrain measurement are unchanged (identical `stats["terrain"]` on three towns). The cost is more ground polygons (hill town seed 6: 3,574 → 17,469) and layout time (0.87 → 1.26 s; valley seed 4: 0.92 → 1.16 s). Where a short street as steep as 34% meets a level one, a 4 m piece bends by up to 0.86 m across its diagonal; 99% of pieces bend by less than 0.25 m.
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
| 0 | rolling | 1.12 s | 62,218 | 20.0 | 1.4 | 1.8% / 5.7% | 0% | 413 (6.1 m) |
| 0 | hill_town | 1.56 s | 62,232 | 25.4 | 12.8 | 2.5% / 6.4% | 1.3% | 427 (21.6 m) |
| 0 | valley | 1.32 s | 62,196 | 22.9 | −4.5 | 2.3% / 5.8% | 0% | 391 (5.4 m) |
| 6 | flat | 0.82 s | – | – | – | – | – | – |
| 6 | rolling | 1.24 s | 60,206 | 20.3 | −2.9 | 1.9% / 6.0% | 1.0% | 558 (6.5 m) |
| 6 | hill_town | 1.57 s | 60,196 | 20.3 | 11.1 | 2.7% / 6.3% | 1.6% | 548 (9.3 m) |
| 6 | valley | 1.01 s | 60,115 | 22.6 | −6.2 | 2.4% / 4.9% | 0% | 467 (5.8 m) |

*Moderate relief (20 m), low-poly plants, one process. The terrain adds about 0.1–0.7 s per town (timings vary by about ±0.3 s between runs on this machine) and about 60,000 faces, or 4–7% of a town's 0.8–1.4 million. Buildings and plants keep their shared meshes. A terrain town has a different street plan from the flat town with the same seed, because its streets grew on the slope.*

**What steering on the slope does.** Averages over seeds 0, 3, 5 and 6, comparing streets grown on the slope with streets grown as on flat ground (`slope_aware=False`), with full plants:

| Terrain | Streets | Layout time | Street grade, 90th pct | Streets over 10% | Streets over 15% | Buildings | Street length (km) | Walls, 90th pct / highest |
|---|---|---|---|---|---|---|---|---|
| hill_town moderate | as on flat | 0.97–1.35 s | 7.5% | 6.5% | 5.1% | 142–204 | 10.7 | 3.2 / 12.3 m |
| hill_town moderate | on the slope | 1.06–1.39 s | 6.3% | 2.6% | **1.9%** | 147–243 | 10.9 | 3.5 / 21.5 m |
| hill_town steep | as on flat | 1.14–1.36 s | 19.3% | 31.2% | 15.5% | 142–204 | 10.7 | 6.5 / 25.5 m |
| hill_town steep | on the slope | 1.19–1.42 s | 10.1% | 10.4% | **2.5%** | 137–237 | 10.6 | 6.8 / 21.8 m |
| rolling steep | as on flat | 1.08–1.35 s | 14.8% | 21.8% | 10.3% | 142–204 | 10.7 | 6.4 / 19.4 m |
| rolling steep | on the slope | 1.08–1.35 s | 9.8% | 9.9% | **3.0%** | 89–189 | 9.7 | 6.6 / 19.1 m |
| valley moderate | as on flat | 0.97–1.38 s | 5.9% | 1.0% | 0.1% | 142–204 | 10.7 | 2.9 / 8.8 m |
| valley moderate | on the slope | 1.10–1.30 s | 5.7% | 0.8% | 0.2% | 128–231 | 10.7 | 3.1 / 8.6 m |
| coastal moderate (sea south) | as on flat | 0.84–1.14 s | 5.3% | 0.2% | 0.1% | 105–164 | 8.4 | 2.7 / 7.5 m |
| coastal moderate (sea south) | on the slope | 0.94–1.29 s | 5.8% | 0.8% | 0.0% | 121–184 | 8.4 | 3.0 / 6.8 m |

- On steep hills the share of streets steeper than 15% falls from 10–16% to 2.5–3%, and the 90th-percentile grade falls from 15–19% to about 10%.
- On moderate relief it falls from 5% to 2%. Valleys and coasts already had gentle streets.
- The cost: refused streets make some steep towns smaller. One steep rolling town has 89 buildings instead of 176.
- Most of the streets that are still steep are main roads (19 of 25 over 15% across the four steep hill towns). About 40% of them are near the river, where they come down to a bridge. A main road keeps its general direction, so it can only bend so far.

![A coastal town and a steep hill town](docs/terrain_step2.png)

*Left: coastal town (seed 0, sea to the south), with the river running down to the sea and the streets stopping above the shore. Right: steep hill town (seed 6), with main roads winding to hold their grade. Blender 5.0 Workbench renders.*

```bash
python -m urban.generate --seeds 6 --terrain hill_town --plan hill.png         # plan view with hillshade
python -m urban.generate --seeds 0 --terrain valley --relief steep --render     # Blender renders
python -m urban.generate --seeds 0 --terrain coastal --coast south --plan coast.png
python -m urban.generate --seeds 6 --terrain hill_town --relief steep --flat-streets --plan before.png   # no slope steering
```

In a city specification: `CitySpec(terrain=Terrain(kind="hill_town", relief="moderate", high_ground="north"))` or `Terrain(kind="coastal", coast="south")`. The planner picks only the kind, the relief (gentle, moderate or steep: about 8, 20 or 45 m), the direction of the hill top and the direction of the sea. A coastal town's river must run towards the sea: validation refuses a course along the coast, and a river with no course runs to the sea. Code turns these into numbers. Generation statistics report the measurements in the table above.

**Plants by moisture and slope.** On terrain, each plant in a park, garden or riverside block is chosen from its usual mix, re-weighted for the spot it stands on (`urban/vegetation.py: habitat_weights`):

- **Moisture** comes from nearness to the river plus where rain gathers (D8 flow accumulation on the natural ground), from 0 (dry) to 1 (wet).
- **Willows and poplars** gain on wet ground. **Pines and scrub** gain on dry or steep ground, and oaks and maples hold the middle.
- **The species never change, only their shares.** On level ground of moderate moisture the shares are exactly the usual mix.
- **Riverside blocks** draw from the bank trees and the woodland species together, so the dry valley sides away from the water get pines and oaks instead of willows.
- **Bare ground:** nothing is planted where the natural ground is steeper than 35°.
- **Street trees** keep one species per street.

`TerrainSettings.habitat=False` (`--plain-species`) turns this off. The same random numbers are drawn either way.

| Off-street plants (no street trees) | Plain mixes | By moisture and slope |
|---|---|---|
| Steep hill town (seed 6), dry slopes (moisture < 0.3, slope > 6°), 505 plants | willow 30%, shrub 26%, poplar 19%, birch 14%, pine 0% | **pine 38%**, shrub 25%, birch 17%, oak 9%, willow 0% |
| Steep rolling town (seed 3), dry slopes, 177 plants | shrub 59%, maple 12%, oak 10%, pine 7% | shrub 58%, **pine 26%**, birch 7%, oak 6% |
| Valley town (seed 0), wet ground (moisture > 0.5), 92 plants | willow 51%, poplar 35%, birch 14% | willow 55%, poplar 22%, birch 12%, oak 7% |

**Countryside woodland.** `Terrain.woodland` can be none (the default), some (about a fifth of the countryside) or wooded (nearly half). Woods grow in patches of a low-frequency noise field, on a jittered 16 m grid:

- They stay outside the town and at least 5 m clear of the roads.
- They keep off the river and its banks, the sea, and ground steeper than 35°.
- Species come from a woodland mix, re-weighted the same way as the town's plants.
- Woodland uses its own random numbers, so the town is identical with or without it (tested).

![Steep hill town with patches of woodland](docs/terrain_vegetation.png)

*Steep hill town (seed 6) with woodland "some": 1,239 woodland trees in patches around the town. Blender 5.0 Workbench.*

| Town seed | Plants | Layout time | Plants (of them woodland) | Faces |
|---|---|---|---|---|
| 0 | plain mixes | 1.26 s | 1,235 | 1,171,307 |
| 0 | by moisture and slope | 1.33 s | 1,235 | 1,189,430 |
| 0 | + woodland some | 1.50 s | 2,384 (1,149) | 2,487,785 |
| 0 | + woodland wooded | 1.91 s | 3,563 (2,328) | 3,811,694 |
| 6 | by moisture and slope | 1.15 s | 1,221 | 1,121,358 |
| 6 | + woodland some | 1.32 s | 2,460 (1,239) | 2,459,517 |
| 6 | + woodland wooded | 1.64 s | 3,925 (2,704) | 4,056,501 |

*Hill town, moderate relief, low-poly plants. Woodland roughly doubles or triples a town's faces, because each tree is an instance of a shared mesh. That's why it is off by default and the planner is told to use it only when a description mentions woods.*

**Measurements and notes for the critic.** `measure_town` now adds a `terrain` entry on hilly ground (it is `None` on flat ground). It is measured on the natural ground inside the town edge:

| Measurement | What it is |
|---|---|
| `relief_m` | height range of the land, 1st to 99th percentile |
| `centre_above_mean_m`, `centre_height_rank` | how high the old centre stands: metres above the town's average, and the share of the town it stands above |
| `high_ground` | direction of the highest tenth of the land from the centre ("centre" if it is within 0.15 of the radius) |
| `valley_rise_m` | how much higher the land far from the river (over 0.45 of the radius) is than the land within 40 m of the water |
| `sea`, `sea_share` | direction of the sea from the centre, and its share of the area inside the town edge (coastal towns only) |
| `street_grade_p90`, `streets_over_15pct`, `wall_max_m` | from the generated streets and walls |

`compare_to_spec` turns these into plain-language notes, for example *"The old centre does not stand on the hill: it is higher than only 27% of the town (-5 m against the average)."* (a valley town judged as a hill town), *"The sea lies east, not south."* or *"The ground rises 44 m across the town, which reads as steep, not moderate (15-32 m)."* There are notes for:

- relief outside its level's band (gentle 3–15 m, moderate 15–32 m, steep over 32 m);
- a hill town whose centre is not high (it must stand above 80% of the town, or 55% when the hill top is off to one side);
- high ground more than 50° from the asked direction;
- a valley whose sides rise less than half the relief above the river;
- a coastal town with under 10% sea, or the sea more than 50° from the asked direction;
- more than 6% of street length steeper than 15%;
- hilly ground when flat was asked for, and the reverse.

The thresholds were set on generated towns from seeds 0–11 and checked on seeds 12–23 (11 terrain requests, 12 seeds each). In the checked half:

- **False notes:** 0 of 132 towns made as asked got a terrain note.
- **Detection:** 131 of 132 towns made from a different request got a note. The pairs were hill town vs rolling, hill town vs valley, high ground north vs south-west, valley vs rolling, valley vs hill town, sea south vs east, coastal vs rolling, three relief mix-ups, and flat vs rolling both ways. The one miss was a rolling town whose river happened to sit low enough to read as a valley.
- In seeds 0–11, 3 of 12 rolling towns happened to put the centre on the highest ground, so they pass as hill towns. That is correct: they look like hill towns.

Measured ranges over all 24 seeds, moderate relief unless stated: relief 18–27 m (gentle 8–12 m, steep 36–49 m); hill town centre above 92–100% of the town; valley sides 14–18 m above the river (rolling: −1 to 14 m); coastal sea share 18–27%; at most 5.5% of street length over 15% (steep rolling ground).

The critic prompt now describes these measurements and how to act on each note. `tests/test_terrain.py` repeats the check on 18 held-out towns.

Limitations, stated plainly:

- **Tall walls.** Most walls are low (90th percentile 3–7 m), but a few reach 20 m. They appear where a lot on high ground borders a road dropping to a bridge, or where back-to-back lots face streets at different heights. Stepped terraces would break these up.
- **The shore is left empty by default.** Coastal towns stop at the town edge, often 30–100 m short of the shore, unless they have a waterfront (see Waterfronts below).
- **The notes judge the coarse shape only.** They check whether the centre is high, where the hill top and sea lie, whether there is a valley and how much relief there is. They don't judge whether the town *looks* like a hill town from the street, and the critic's terrain strategies are barely exercised: on the six terrain descriptions the planner alone already met the intent (see the benchmark below).
- **Plants have no seasons, age or new species yet.** The habitat only re-weights existing species. With woodland on, the aerial camera frames the woods as well, so the town looks smaller in the frame.
- **Workbench only.** The renders above are Workbench. Eevee and Cycles read the same scene but were not checked.

## Waterfronts

A coastal town can now reach the water (`urban/waterfront.py`). Without a waterfront its streets stop at the 1 m contour. Blocks are only the land that streets enclose, so the last row of streets never closes, and the town ends 30–100 m short of the sea. `CitySpec.waterfront.kind` changes that:

- **none** (the default): as before. Hill and valley towns made before waterfronts existed are identical, byte for byte (`tests/test_waterfront.py` checks recorded hashes for six terrain towns). Coastal towns with a river differ in one way: the green strips along the river banks now stop at the shore. They used to run 50–100 m out over the sea. That fix removed 5–7 strips per town and changed nothing else, and the three coastal hashes were re-recorded for it.
- **quay:** a harbour street along the shore with a paved quay 10 m wide between it and the water. A vertical stone quay wall with a coping runs down below the sea floor, and the sea floor in front of it is dredged to −3 m.
- **promenade:** a seafront street with a 6 m walk, a low sea wall and a sand beach below it.
- **harbour:** the same quay, plus a sheltered basin in front of part of it with a rubble breakwater and timber jetties (below).

![The same coastal town with no waterfront, a quay and a promenade](docs/waterfront_plans.png)

*Seed 0, sea to the south, moderate relief. Top: no waterfront (the town stops about 120 m from the water). Middle: quay. Bottom: promenade with its beach. Plan views, drawn without Blender.*

**How it is built.**

- **Shoreline.** The sea-level contour of the natural ground, smoothed, with the river mouth bridged over (scikit-image `find_contours`, already installed with the buildings project). It is cut to the town edge.
- **Harbour street.** A main road parallel to the shoreline, inland by the quay's width. It joins the street graph right after the ground is made, before anything else grows.
- **Main roads** heading for the sea turn straight down to it once they are within 35 m, so they meet it squarely, not at a glancing angle.
- **Side streets** may end on it in a T-junction. Nothing is built on its sea side.
- **River banks.** Where a river reaches the sea, a street runs along each bank from the harbour street to the first main road, so the land by the river mouth is divided into blocks instead of one large riverside park.
- **Trimming.** Once the town has grown, the harbour street is cut back to the last street that meets it, so it does not run on along an empty shore.
- **Heights.** The harbour street's junctions are held at least 2 m above the sea when the streets are graded. The quay is flat across at the street's height.

Kind is the only thing the planner picks. Every number (quay width, street height, wall depth, beach width) is a table in `urban/waterfront.py`.

**Measured on six coastal towns** (seeds 0–5, sea to the south, moderate relief, real plants):

| | no waterfront | quay | promenade |
|---|---|---|---|
| Distance from the shoreline in town to the nearest lot (median per town) | 48–123 m | 32–46 m | 42–46 m |
| Lots | 136–172 | 139–216 | 166–216 |
| Harbour street (after trimming) | – | 0.51–0.81 km | 0.48–0.79 km |
| Quay or walk height above the sea | – | 2.0–4.2 m | 2.0–5.5 m |
| Wall mesh faces | – | 92–148 | 80–144 |
| Layout time, stand-in plants (best of 3, median over seeds) | 0.47 s | 0.63 s | 0.69 s |
| Generation with real plants | 1.03–1.64 s | 1.04–1.88 s | 1.09–1.80 s |

The extra layout time comes from the larger town: more streets, blocks and lots near the sea. The walls add 80–148 faces and the ground mesh is unchanged in size, so the face count moves only with the number of buildings and plants.

```bash
python -m urban.generate --seeds 0 --terrain coastal --coast south --waterfront quay --plan quay.png
python -m urban.generate --seeds 0 --terrain coastal --coast south --waterfront promenade --plan seafront.png
```

In a city specification: `CitySpec(terrain=Terrain(kind="coastal", coast="south"), waterfront=Waterfront(kind="quay"))`. Validation refuses a waterfront on a town that is not coastal and says how to fix it. The planner prompt maps "harbour" and "port" to harbour, "quay", "docks" and "wharf" to quay, and "seafront", "promenade", "esplanade" and "beach" to promenade. The critic prompt tells it to set a waterfront when a coastal town stops short of the sea.

**Scene format and materials.** No new keys. The quay and the sea wall are one more world-space raw mesh in `terrain` (`source.kind` `quay_wall` or `sea_wall`, roles `wall` and `coping`), and the walk is ground polygons with role `quay` or `promenade`. The beach is a third material, `sand`, on the ground grid. It is listed only when it is used, so other towns' ground meshes are unchanged. With textured materials, the new roles map to the existing stone, paving and concrete patterns, so the Blender scripts needed no change. Workbench and plan views use the flat colours.

**Harbour basins** (`urban/harbour.py`, `waterfront.kind` harbour). A harbour town has the same streets, blocks and buildings as a quay town (a test checks this). It adds water-side structures only:

- **Site.** A 170 m stretch of quay wall. When the river reaches the sea in town, the basin sits beside the river mouth on the side nearer the centre, with its open end towards the mouth. Otherwise it sits in front of the town centre. A stretch of quay shorter than 90 m gets no basin.
- **Basin.** The sea floor from just behind the quay wall to past the breakwater is dredged to −3.5 m.
- **Breakwater.** A rubble mound (sides sloping 1 in 1.5 from below the sea bed) with a 5 m concrete crest walk 2.8 m above the sea. It leaves the quay wall at the end of the basin away from the river, runs 65 m out to sea, turns through a cut corner and runs back along the shore, leaving the harbour mouth open over 35% of the basin. A small beacon tower stands on its head.
- **Jetties.** Two to four timber decks, 3 m wide and 32 m long, square off the quay wall in the sheltered part of the basin, 0.3 m below the quay and on two rows of posts driven into the sea bed.

The breakwater and the jetties are two more world-space raw meshes in `terrain` (`source.kind` `breakwater` and `jetties`), so there are no new scene keys. Their new roles (`rubble`, `beacon`, `lantern`, `deck`, `post`) map to the existing stone, concrete and wood patterns. The plan view draws them from above, so the critic sees them.

![Harbour basins in two coastal towns](docs/harbour_plans.png)

*Plan views (stand-in plants), cropped to the harbour. Left: seed 0, sea to the south, the basin beside the river mouth. Right: seed 2, sea to the west, no river, the basin in front of the town centre.*

Measured on six coastal towns (seeds 0–5, coasts south, north, west, east, south-east and south, the third and fifth without a river, stand-in plants):

| | quay | harbour |
|---|---|---|
| Basin length | – | 170 m in all six |
| Breakwater length along its crest | – | 145–181 m |
| Jetties | – | 3 in all six |
| Breakwater and jetty faces | – | 323 |
| Terrain faces (ground, sea, walls, quay) | 61.5–63.8k | +323 |
| Layout time (best of 3) | 0.58–0.73 s | 0.56–0.75 s, within the noise |

Two of these towns (seeds 0 and 2) were rendered in Blender 5.3.1 with Workbench. The breakwater, beacon, jetties, quay wall and water showed with no gaps, floating parts or z-fighting. From the aerial view the crest walk is only a little lighter than the rubble slopes.

**Bridges with form** (`urban/bridges.py`, `CitySpec.river.bridges`; any town with a river, not only coastal ones):

- **plain** (the default): as before, the street surface carried across.
- **beam:** a concrete deck slab 0.8 m deep with parapets, piers at most 14 m apart in the channel, and an abutment in each bank.
- **arch:** stone segmental arches of up to 22 m, springing 0.3 m above the water, with spandrel walls up to the deck, piers between the arches, stone parapets and abutments.

The structure reaches 4 m into each bank beyond the water. On terrain, the junctions at either end of a beam or arch bridge are held so that the street surface stands at least 2.6 m (beam) or 3.4 m (arch) above the water, and the approaches ramp up to it. On flat ground the river has no channel, so a bridge gets its parapets only. Each town's bridges are one raw mesh in `terrain` (`source.kind` `bridges`), with roles `concrete` or `wall` and `coping`, which map to the existing concrete and stone patterns.

Measured on six towns per ground type (seeds 0–5, stand-in plants):

| | bridges | bridge faces | layout time (median) | 90th-percentile street grade |
|---|---|---|---|---|
| flat, plain / beam / arch | 1–3 | 0 / 48–156 / 48–156 | 0.47 / 0.49 / 0.53 s | – |
| valley, plain / beam / arch | 1–3 | 0 / 132–294 / 150–318 | 0.84 / 0.92 / 0.89 s | 5.5–6.6%, unchanged |
| hill town, plain / beam / arch | 1–2 | 0 / 132–264 / 150–300 | 0.76 / 0.85 / 0.78 s | 5.5–6.8%, unchanged |

The planner prompt maps "stone bridge", "arched bridge", "old bridge" and "medieval" to arch, and "modern bridge" and "concrete bridge" to beam.

**Measurements and notes** (`urban/measure.py: measure_waterfront`, coastal towns only). The critic gets `measurements.waterfront`:

- `shore_reach_m`: the median distance from the shore inside the town edge (the river mouth left out) to the nearest street, quay or promenade.
- `waterfront_share`: the share of that shore within 20 m of one.
- `kind`, and for a harbour its basin length, breakwater length and number of jetties.

Calibrated on coastal towns with seeds 0–11 (coasts and relief varied, every fourth town without a river) and checked on seeds 12–23:

| | none | promenade | quay or harbour |
|---|---|---|---|
| shore_reach_m, seeds 0–23 | 25–114 m | 11–47 m | 1.4–23 m |
| waterfront_share, seeds 0–23 | 0.00–0.42 | 0.40–1.00 | 0.48–0.99 |

When a waterfront is asked for, `compare_to_spec` notes when none was built (the shore does not run through the town), when less than 30% of the shore has a street or quay within 20 m, and when a harbour has no basin. A coastal town with no waterfront asked for gets no note. Its `shore_reach_m` is in the measurements, and the critic prompt tells it to set a waterfront when the description puts the town on the water.

Limitations, stated plainly:

- **Rendered only in part.** Quay, promenade and harbour towns and the coastal town before the change were rendered in Blender 5.3.1 with Workbench on the project owner's machine, and looked right. Beam and arch bridges were not seen up close (the default cameras miss them), and Eevee and Cycles were not checked. Blender is not installed in the container where this was built. The geometry is checked by tests (vertical wall faces facing the sea, founded below the dredged floor, ground under the quay; bridge faces planar and facing out, decks clear of the water, piers only in the channel, arches above the water), and the figures above are plan views.
- **Bridges are simple shapes.** There are no cutwaters on the piers, no voussoirs, and no railings other than solid parapets. The arch count comes from the span alone, not from the style of the town.
- **Raised decks bring their approaches up too.** The street rises up to 3.4 m above the water. The whole edge from junction to junction ramps, and lots facing it are terraced to match. A bridge whose junctions are far from the river ramps gently but over a long way.
- **On steep coasts the quay is high.** The harbour street follows the ground, so with steep relief the quay stands up to 11 m above the sea, with a wall of about 15 m.
- **The layout is redrawn.** The harbour street's side streets draw from the same random sequence, so a coastal town with a waterfront is a different draw of the same town, not today's town with a quay added. On average it has more lots (172 against 128 over six seeds with stand-in plants), but one seed in six came out smaller.
- **The shore beyond the town is left natural.** The harbour street stops at the last street that meets it.
- **One basin, one shape.** A harbour always has one basin of the same size and one L-shaped breakwater. The basin is not cut into the land, and there are no boats, cranes, slipways or moorings. On a strongly curved shore the breakwater's run along the shore comes out shorter or longer (145–181 m over six towns).
- **The share measure overlaps a little.** Without a waterfront, up to 42% of the shore can lie within 20 m of a street on some seeds, and with one as little as 40%. So the note fires only below 30%, which catches a missing waterfront but not a weak one.
- **A bias at junctions** (found while building this, not fixed here): when the streets are graded, every junction's target height is raised to the river's water level at the nearest point of the river plus 1.2 m, however far away the junction is. In one coastal town (seed 5) this lifted junctions about 400 m from the river by up to 5 m. Harbour-street junctions are exempt. Fixing it for every street would change the recorded terrain towns, so it is left for a separate change.

## Street furniture and squares

![Street furniture and squares](docs/streetscape.png)

*Top: plan view of the fountain square in seed 0 (light paving, a ring of trees, benches round the fountain, lamps and bollards as dots); the same square at eye level; the market square in seed 3. Bottom: the market square from above; the monument square in a hill town (seed 6); the fountain square with stone materials in Eevee. The other five are Blender 5.0 renders (the `bpy` module, in the container), Workbench unless noted, of crops of the town round the square.*

`CitySpec.streetscape` has three settings, each `none` by default. With all three at `none` the scene JSON is byte-identical to before (the recorded hashes in `tests/data` still pass):

- **`furniture`** (none, some, full). `some` puts street lamps on the main roads and in the old town, on both sides of the street. `full` puts them on every street (local streets on one side, alternating from street to street), and adds benches along the inside of parks, along a promenade or quay facing the sea, and round the square, plus bollards every 4 m along the square's edge. Leftover plazas with at least 700 m² and room for it get a tree and two benches. Lamps stand on the kerb line, half-way between the street trees, at least 1.5 m from any tree. In old, organic districts (regularity under 0.3, within 0.75 of the town radius) they are 3.9 m cast-iron lanterns. Elsewhere they are 7 m street lights with an arm out over the street.
- **`boundaries`** (none, auto, fences, hedges, walls). These run along the front of every house garden, 0.25 m inside the lot, with a 1.4 m gap in line with the front door. `auto` gives low stone walls (0.9 m) in old, organic districts, and hedges (1.1 m) or picket fences (1.0 m) in suburbs and grids. Parks get 1.1 m railings with a gate in the middle of each edge, whichever option is chosen.
- **`square`** (none, plain, fountain, monument, market). The old-centre block nearest the centre with 1,200 to 6,500 m² of land (a mixed block if the centre has none) is paved instead of built on. It gets trees every 10 m round its edge and a lantern in each corner. The centrepiece goes at the point furthest from the edges: an 8 m octagonal fountain or an 11 m obelisk on steps, each with six benches facing it, or rows of market stalls in three colours, back to back across 4 m aisles.

Lamps, benches, bollards, the fountain, the monument and the stalls are 9 shared meshes (20 to 108 faces each) placed as instances. Fences, walls, hedges and railings follow each lot and the ground, so they are one world-coordinate mesh (`source.kind` "boundaries") in `Town.terrain`, like the bridges. No new scene keys were needed. New material roles (`metal`, `light`, `wood`, `stone`, `plinth`, `water`, `leaf`, `fence`, `railing`, `canvas`) have flat colours for Workbench. Textured towns also get UVs and `pbr` descriptors (metal at metallic 0.8, glass, wood, stone, leaf) through `texture_terrain`.

**Terrain.** The square is one plane fitted to the streets round it, as parks are. Every piece of furniture stands on top of the paving under it: the sidewalk, square, park, plaza, quay or promenade, with its layer offset, else on the ground mesh (tested to within 5 cm). Boundaries stand on each lot's terrace, and park railings on the park's plane.

**Determinism and layout.** Furniture and boundaries draw from their own random numbers after the layout, so turning them on adds instances but moves no building or tree (tested). A square is the exception: its block is no longer split into lots, so the lots after it in the loop draw different random details.

**Agents.** The LLM picks the three words. The planner prompt maps "gas lamps" and "street lamps" to `some`, "benches" and "pedestrian-friendly" to `full`, "picket fences", "hedgerows" and "walled gardens" to boundaries, and "town square", "fountain", "war memorial" and "market place" to the square. Every size, spacing and position comes from code (`urban/furniture.py`). The measurements carry `streetscape` counts (lamps, lanterns, benches, bollards, stalls, boundary metres by kind, square area). `compare_to_spec` notes a square that found no block, or furniture that placed no lamps. The critic is told how to fix them: a larger `old_town_size` or `block_size` gives the centre bigger blocks.

**Measured cost** (seeds 0–3, with the plant meshes already built; everything on, fountain square):

| | instances | faces | layout time |
|---|---|---|---|
| flat, before | 1,224–2,043 | 1.03–1.82 M | 0.47 s |
| flat, streetscape on | 1,446–2,336 (+170 to +290) | 1.05–1.83 M (+12 to +15 k) | 0.59 s |
| hill town, before | 805–1,497 | 0.67–1.27 M | 0.96 s |
| hill town, streetscape on | 979–1,740 (+170 to +245) | 0.68–1.27 M | 1.01 s |

Seed 0 with everything on has 145 lamps (64 of them lanterns), 18 benches, 42 bollards, 1,984 m of boundary (311 m wall, 513 m hedge, 440 m fence, 720 m railing) and 12,152 furniture and boundary faces. The planning-benchmark oracle is unchanged at 75 of 100 towns: no benchmark spec sets a streetscape. No agent run was made with the new fields.

Limitations, stated plainly:

- **Workbench shades the square dark at eye level.** It is light in plan views and in Eevee. This is Workbench's lighting of a large flat surface seen at a grazing angle, not the paving colour.
- **Lamps are sparse on short streets.** A street edge shorter than 22 m gets no trees and no lamps, as before. Old-town streets are cut into many short edges, so their lamps are uneven.
- **One square per town, and a simple one.** There are no paths across parks or squares, and no café tables, kiosks, statues of figures or bandstands. Stalls are always in the same four rows round the middle.
- **No boundaries on the side and back edges of lots.** Only the street front is fenced. Corner lots are fenced on their main frontage only.
- **Rendered on crops in the container only.** The figures were checked in Blender 5.0 (`bpy`) with Workbench and Eevee. Cycles and the full-town default cameras were not checked with furniture.

## Planting palettes, seasons and plant hedges

![The same street in five plantings](docs/planting_street.png)

*Seed 0, the same house front at eye level, full-detail plants, Blender 5.3.1 Workbench (the `bpy` module, in the container). Top left is the town as before (temperate summer, box hedges); the others set `planting` and `streetscape.hedges: plant`.*

Two new settings, both off by default. With the defaults the scene JSON is byte-identical to before (checked on a default town, a fully furnished textured town and a wooded valley town with real flora plants, and by the recorded hashes in `tests/data`):

- **`CitySpec.planting.palette`** (temperate, flowering, orchard, mediterranean, alpine) picks the species of the street trees, parks, park shrubs, gardens, river banks and woods (`urban.vegetation.PALETTES`). `temperate` is the mix towns have always had. `flowering` gives cherry street trees and lilac and hydrangea in gardens and parks. `orchard` puts apple and cherry trees in gardens, parks and woods. `mediterranean` gives olive, cypress and palm streets and parks, pampas by the river, and pine, olive and cypress woods. `alpine` gives spruce and pine parks and woods. The layout is the same: only the species drawn at each planting spot change, so every building stays where it was (tested). The new species have habitat weights for terrain towns: olives and cypresses favour dry slopes, spruce cool steep ground, bamboo and pampas wet ground.
- **`CitySpec.planting.season`** (null, spring, summer, autumn, winter) draws every plant variety in that season, using flora 0.7: blossom in spring, autumn colours, bare deciduous trees in winter. The plants keep the same positions, sizes and seeds in every season (tested). The ground and lawns do not change colour.
- **`streetscape.hedges`** (box, plant). `box` is the plain green slab hedge as before. `plant` replaces it with clipped hedges from flora (`urban.meshes.hedge_meshes`): 13 shared meshes, 1 to 4 m long in 0.25 m steps, instanced along each frontage in equal pieces of the nearest stock length (pieces overlap or part by at most 12 cm). They stand on the lot's terrace like the box hedges and follow the town's plant detail: at low detail a hedge piece is 6 to 24 faces, and at full detail it has a clipped leaf shell.

**Measured cost** (seed 0, real flora plants, including building the plant meshes):

| | instances | faces | layout time |
|---|---|---|---|
| default | 904 | 758 k | 0.90 s |
| mediterranean | 904 | 749 k | 0.79 s |
| flowering, spring | 904 | 680 k | 1.14 s |
| orchard, autumn | 904 | 694 k | 1.03 s |
| hill town, alpine, winter, some woods | 2,901 | 2.38 M | 1.96 s |
| hedges as boxes | 904 | 758 k | 0.93 s |
| hedges as plants (595 m) | 1,076 (+172 pieces) | 762 k (+3.2 k) | 0.93 s |

The planning-benchmark oracle is unchanged at 75 of 100 towns (re-run): no benchmark spec sets the new fields. No agent run was made with them. The planner prompt maps "Mediterranean", "olive groves" and "cypress-lined" to mediterranean, "orchards" and "fruit trees" to orchard, "blossom" and "garden city" to flowering, "alpine" and "spruce" to alpine, and seasons named in the description to `season`.

**Fixed (2026-12-12):** the flowering and mediterranean palettes crashed on rolling, valley, coastal and hill-town terrain without woodland (`KeyError: 'pine'` or `'oak'`). Riverbank trees on terrain drew from the default wood mix, whose species those palettes do not load. They now use only loaded species. Every other combination gives a byte-identical scene (58 of 58 checked), and `tests/test_planting.py` covers both palettes.

**Versions.** Needs flora 0.7 (pinned in `requirements.txt`).

Limitations:

- **Seasons are on the plants only.** Lawns, parks and the countryside keep their summer colours, and there is no snow.
- **Plant hedges only replace hedges along house fronts.** Parks keep their railings, and walls and fences are unchanged.
- **`with_plant_detail` does not rebuild plant hedges.** They keep the detail the town was laid out with.
- **Palettes are fixed lists.** There is no per-district planting, and the street species are not picked by street width.

## Materials and textures

![The same street: flat colours in Workbench, flat colours in Cycles, textured in Cycles](docs/materials_street.png)

*Left to right: Workbench (as every plan view and benchmark render), Cycles with flat colours, Cycles with materials (rowhouses brick, shops stone, houses timber siding, plus street, sidewalk and grass).*

`CitySpec.materials` has a `style` (flat, auto, brick, stone, stucco, timber) and a `weathering` (new, lived_in, old). The default `flat` gives exactly the old scene: the scene JSON of a flat town and of a hill town is byte-identical before and after this change. With any other style:

- **Buildings** get a pba finish (pba 0.4): `auto` picks by kind (terraces mostly brick, also stucco or stone, with slate or tile; houses mostly siding with shingle, also brick or stucco; shops and civic buildings brick, stone, stucco or concrete, malls concrete or stucco with membrane); a named style puts that wall material on every building but the malls.
- **Plants** are textured raw meshes from flora 0.6 (bark by species, leaf colour noise).
- **Ground** polygons get a `pbr` descriptor by role (asphalt streets and parking, paving on sidewalks and in the centre, grass on lawns, gardens, banks and the country, glossy water). Their UVs are plan x, y, so the scene stores nothing more for them. The terrain grid gets plan-x, y UVs and retaining walls get stone.
- **Per-instance variation** goes through the placement: `tint` (an RGB offset of up to about 4%) and `wear` (added to the weathering), seeded per instance after every layout draw. Blender stores them on the object and the shader reads them with Attribute nodes, so instances still share one mesh.

The layout is unchanged by materials: same instances, positions, meshes and ground polygons (tested). The planner prompt maps words such as "red-brick", "stone village", "whitewashed" or "clapboard" to a style, and the critic is told never to change materials, because the plan view and the measurements do not show them. The district benchmark is therefore not affected and was not re-run.

**Cost.** Generating the default town (seed 0) takes 0.86 s flat and 1.10 s with `style: auto` (building UVs for every design). Rendering the example street above (6 buildings, 7 full-detail trees, 1,100 px, 64 samples) takes 73 s in Cycles on the CPU, against 56 s with flat colours. A hill town of radius 250 m renders in Workbench in 2.5 s either way, with 0 pixels different.

**Versions.** Needs pba 0.4 or later and flora 0.7; `requirements.txt` pins pba 0.8 and flora 0.7. The three `blender/pbr_materials.py` files must be the same, which a test checks when the generators are installed side by side.

**Limitations.** Patterns are procedural only (no image textures). Leaf cards have no alpha cut-outs. Materials show only in Eevee and Cycles; the `top` plan view stays flat on purpose.

## Fly-through video

`python -m urban.generate --seeds 0 --flythrough` renders a short video of the town (12 s, 24 frames a second, 1280x720 by default) next to the still views. The camera comes in from beyond the town edge about 130 m up, glides down to cruise about 26 m above a main road into the centre, and ends circling the centre while looking at it.

| Flat town (seed 0) | Hill town (seed 6) | Valley town (seed 4) |
|---|---|---|
| [![Fly-through of a flat town](docs/flythrough/town_flat_seed0.gif)](docs/flythrough/town_flat_seed0.mp4) | [![Fly-through of a hill town](docs/flythrough/town_hill_seed6.gif)](docs/flythrough/town_hill_seed6.mp4) | [![Fly-through of a valley town](docs/flythrough/town_valley_seed4.gif)](docs/flythrough/town_valley_seed4.mp4) |

*12 s fly-throughs with full-detail plants (7.8–9.1 million faces), rendered in Eevee on an RTX 3090 at 1280x720 in about 80 s each. Click a preview for the video (960 px, H.264, 1.7–2.1 MB); the previews are GIFs at 400 px and 8 frames a second. The hill and valley towns include the smooth street surface described under Terrain.*

**How it works** (`urban/flythrough.py`). The path is plain geometry on the generated town, so it is tested without Blender and the same town always gives the same flight:

- **Route.** Shortest path on the street graph (main roads count at half the cost of local streets) from the main-road junction nearest 0.85 of the radius to the junction nearest the centre, extended outwards on the road's line for the approach. When the route comes within 0.22 of the radius of the centre, the camera turns onto a 160° circle round it. The plan path is smoothed over about 50 m, so corners are rounded.
- **Height.** High at the start (0.32 of the radius above the ground), easing down to cruise height over the first 40% of the route, and 14 m higher for the circle. A clearance map (4 m cells) holds the top of every building and plant from their placed bounding boxes; the camera always stays at least 10 m above the tallest object within 18 m. On terrain, heights are above the ground mesh.
- **Aim.** Along the route the camera looks at the road ahead, further ahead the higher it is (at least 80 m, about 20° down); during the circle it looks at the centre. Frames are spaced by distance, easing in at the start and out at the end.
- **Scene format.** The flight goes into the scene as an optional camera, `cameras["flythrough"] = {"fps", "lens", "frames": [{"location", "target"}, ...]}`, checked by `urban.scene.scene_payload`. Towns carry no flight unless asked for one, so existing scenes and their hashes do not change.
- **Blender.** View `flythrough` in `blender/build_scene.py` keys the camera once per frame (quaternions, kept on one side so it never spins the long way round), renders every frame to `flythrough/0001.png ...` with a sky background, and encodes `flythrough.mp4` (H.264) with `ffmpeg` if it is on the PATH, else with Blender's own encoder through the sequencer. If neither works the frames are kept and the stats say so.

```bash
python -m urban.generate --seeds 0 --flythrough                                    # flat town, 12 s
python -m urban.generate --seeds 6 --terrain hill_town --flythrough --seconds 8    # hill town, 8 s
python -m urban.generate --seeds 0 --flythrough --engine EEVEE --video-width 1920  # Eevee, full HD
```

```python
from urban.flythrough import flight_path
from urban.generate import TownSpec, make_generated_town
from urban.scene import render_scene

town, parts = make_generated_town(TownSpec(seed=0))
town.cameras["flythrough"] = flight_path(town, parts["plan"], seconds=12, fps=24)
render_scene(town.scene(), views=("flythrough",), resolution=1280)   # workspace/runs/<id>/flythrough.mp4
```

**Cost.** Planning the flight takes about 0.02–0.3 s. Rendering is the cost, and a GPU changes the best engine:

| Where | Detail | Engine (16 samples) | Seconds a frame (1280x720) | 12 s video (288 frames) |
|---|---|---|---|---|
| Container, CPU only | low-poly plants, seed 0 | Workbench | 1.4 | about 7 min |
| Container, CPU only | full-detail plants, seed 0 (7.8 M faces) | Workbench / Cycles / Eevee (64 samples) | 9.5 / 44 / 231 | |
| RTX 3090, Blender 5.3.1 | full-detail plants, seed 0 | Cycles (OptiX) / Eevee | 2.67 / 0.42 (24-frame test) | |
| RTX 3090, Blender 5.3.1 | full-detail plants, seed 0 (7.8 M faces) | Eevee | 0.23 | 74 s, 11 MB |
| RTX 3090, Blender 5.3.1 | full-detail plants, hill town seed 6 (9.1 M faces) | Eevee | 0.26 | 82 s, 13.5 MB |

With a GPU, use Eevee: `python -m urban.generate --seeds 0 --detail full --flythrough --engine EEVEE`. Without one, use Workbench. For video, Eevee and Cycles default to 16 samples (`--samples`), Cycles denoises and uses a GPU when there is one (OptiX, CUDA, HIP, Metal or oneAPI; `--device auto` in `blender/build_scene.py`).

**Limitations.**

- **The flat ground ends.** Flat towns have ground polygons only out to the town extent, so the edge of the green ground shows against the sky on the approach and at the horizon. Terrain towns have a ground mesh to the countryside edge.
- **One kind of flight.** Always in over one main road and round the centre; there is no choice of street, no low street-level pass and no flight over the river or harbour. The camera does not check for bridges or terrain between it and its target, only for objects below and around it.
- **Not exposed to agents.** The MCP `render_city` tool still renders stills only (`VIEWS` is unchanged); the video is a command-line and Python feature. Benchmark and measurement renders are unaffected.
- **Eevee and Cycles.** Both full-detail videos were rendered in Eevee on an RTX 3090 and checked frame by frame: no black patches or missing objects. Cycles shaded overlapping junction discs on the same ground layer black; Eevee and Cycles now lift ground polygons by 0–3.5 mm by index (Workbench unchanged). On hill towns the junctions showed as sharp ledges at eye level (fixed since: see the street surface under Terrain), and the camera passes close to roofs and crowns at the end of the circle. Both encoders were checked: `ffmpeg` and, with no `ffmpeg` on the PATH, Blender's sequencer (H.264, every frame present).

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

**Terrain descriptions.** Eight more descriptions test terrain and waterfronts. They are a separate group (`--group terrain`), so the 20 town descriptions and their results above are unchanged:

| Case | Description | Intended terrain |
|---|---|---|
| t01 | a hill town crowned by its old market place, with a river in the valley below | hill town, river |
| t02 | a steep hill town climbing towards a castle hill to the north, with no river | hill town, steep, high ground north, no river |
| t03 | a market town along a broad river valley, the land rising gently on both sides | valley, gentle, river |
| t04 | a mill town in a steep, wooded river valley | valley, steep, woodland, river |
| t05 | a harbour town on the south coast, where a river meets the sea | coastal, coast south, river, waterfront harbour |
| t06 | a seaside town looking east over the sea, with no river | coastal, coast east, no river |
| t07 | a fishing port on the west coast with a harbour, where a river crossed by old stone bridges reaches the sea | coastal, coast west, river, waterfront harbour, arch bridges |
| t08 | a seaside resort facing south, with a long promenade above a sandy beach and no river | coastal, coast south, no river, waterfront promenade |

The specification is scored on terrain kind, relief, high-ground and coast direction (within 50°), woodland, waterfront kind and bridge style where stated. Intent is judged on the town by the terrain and waterfront notes above. **Oracle: the reference specifications meet the intent in 40 of 40 towns (5 seeds, 49 s with real plants).** The town oracle is still 75 of 100. t07, t08 and t05's waterfront point were added after the first agent run below, which covers t01–t06 without the waterfront point. The second run covers all eight.

Agent results (gpt-5.6-luna, one run, run by the project owner, before the waterfront points):

| Configuration | Planner score | Final score | Intent met | Critic rounds | Time per town |
|---|---|---|---|---|---|
| planner only | 1.00 | 1.00 | 100% (6/6) | – | 4 s |
| planner + critic | 1.00 | 1.00 | 100% (6/6) | 0.2 | 8 s |
| oracle (reference specification, no LLM) | 1.00 | 1.00 | 100% (of 30 towns) | – | – |

The planner read every terrain point correctly: kind, relief, hill-top and coast direction, and woodland. Every town measured as intended without the critic. The critic revised only once, on t01, and that town still met the intent. **These six descriptions are easy: they don't yet test the critic.** The reference specifications already meet the intent in every town, so no town needs fixing. Harder cases would combine terrain with districts, for example a grid suburb on the far side of a hill, where slopes can squeeze a district.

Second run (gpt-5.6-luna, 2026-12-12, all eight descriptions with the waterfront points, pba 0.8 and flora 0.7 installed):

| Configuration | Planner score | Final score | Intent met | Critic rounds | Time per town |
|---|---|---|---|---|---|
| planner only | 1.00 | 1.00 | 100% (8/8) | – | 4 s |
| planner + critic | 1.00 | 1.00 | 100% (8/8) | 0.4 | 10 s |

The planner also read the two new coastal cases right: the west-coast harbour with arch bridges (t07) and the south-facing promenade with no river (t08). The critic revised t01, t03 and t06 once each, and each still met the intent. The conclusion above stands: these cases do not yet test the critic.

### Results (gpt-5.6-luna, 20 descriptions)

| Configuration | Planner score | Final score | Intent met | Critic rounds | Time per town |
|---|---|---|---|---|---|
| planner only | 1.00 | 1.00 | 60% (12/20) | – | 4 s |
| **planner + critic** | 1.00 | 1.00 | **100% (20/20)** | 0.5 | 8 s |
| oracle (reference specification, no LLM) | 1.00 | 1.00 | 75% (of 100 towns) | – | – |

- **The planner reads descriptions correctly.** Every intended point was right in all 20 specifications: rivers and their courses, sizes, roads, block sizes, parks, and each district's direction and character, including "medieval core" as the old town at the centre rather than a district. (Scores are after one change to the benchmark: the first version counted any district that was not asked for as a miss, which marked down three reasonable readings, such as old-town districts all round for "winding lanes all round its little centre". Only an unrequested grid now counts.)
- **The critic closes the gap between a correct specification and a town that shows it.** Without it, 8 of 20 towns had a requested district squeezed too small to read by the river, the main roads or the old town, even though the specification was right. With it, all 20 were fixed, in one or two revisions, mostly by enlarging the town or moving the river. No revision made a town worse.
- **Caveat:** the critic is guided by the same measurements that judge intent, so 100% shows that it acts on them well, not that the towns would satisfy a human reader in every case. A human rating of the plan views would be the stronger test; the plan views of every run are kept in `workspace/runs/`. One run per description; LLM output varies between runs. Per-description results: [`docs/results/benchmark_run1.csv`](docs/results/benchmark_run1.csv).
- **Second run** (2026-12-12, same model, pba 0.8 and flora 0.7 installed): planner + critic met the intent in 20 of 20 towns again (0.3 critic rounds, 10 s per town), and planner only in 16 of 20 (c06, c08, c16 and c19 missed), against 12 of 20 in the first run. Every planner specification scored 1.00 again. The gap between the runs is the spread of LLM output from run to run, so the planner-only rate is best read as 60–80%.

```bash
python -m urban.benchmark oracle --seeds 5                      # the ceiling, no LLM
python -m urban.benchmark run --configs full planner_only       # 20 descriptions x 2 configs
python -m urban.benchmark oracle --group terrain --seeds 5      # the 8 terrain descriptions
python -m urban.benchmark run --group terrain                   # needs an API key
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
urban/waterfront.py    coastal waterfronts: shoreline, harbour street, quay or promenade, quay and sea walls
urban/harbour.py       harbour basins: site, dredged floor, breakwater and jetties
urban/bridges.py       bridge structures: beam (slab, piers, parapets) and arch (stone arches, spandrels)
urban/furniture.py     street furniture, garden boundaries and the main square: meshes and placement
urban/designs.py       building designs per kind (house, rowhouse, commercial, civic, mall) via the buildings project
urban/generate.py      the whole town: land use, lots, buildings, plants, ground, cameras; command line
urban/flythrough.py    the fly-through camera path: route, heights clear of roofs and crowns, aim
urban/spec.py          city specification (Pydantic) and its mapping to generator settings
urban/measure.py       district and terrain measurements, notes against the specification
urban/mcp_server.py    MCP server: schema, validation, generation, rendering, export
urban/agent/           LangGraph planner and critic agents, CLI
urban/benchmark.py     planning benchmark: 20 town + 8 terrain descriptions, scores, oracle, report
blender/build_scene.py writes the meshes, ground and instances in Blender and renders the views and the fly-through
tests/                 placement, town layout, streets, blocks, mesh format, scene validation, runner
```

## Roadmap

- **District generator (done):** grown street networks, blocks, land use, lots, buildings and plants.
- **More variety:** hills and terrain, a market square, industrial edges, larger cities with several historic cores.
- **City specification:** extent, river, main roads and districts, each with a street pattern, block size and land-use mix.
- **City specifications, measurements and MCP server (done).**
- **Planning agents (done):** planner and critic with measured notes, revert and approval guards.
- **Benchmark (done):** with the critic, 20 of 20 descriptions produce a town that measures as intended, against 12 of 20 for the planner alone.
- **Terrain (done):** hill towns, valleys, rolling ground and coasts, with streets that steer on the slope, graded streets, terraces, retaining walls, plants chosen by moisture and slope, optional woodland, terrain measurements and notes for the critic, and 6 terrain descriptions in the benchmark. With gpt-5.6-luna, all six terrain descriptions met the intent with or without the critic. Next: harder terrain descriptions that combine terrain with districts.
- **Waterfronts (done):** a harbour street along the shore with a quay or a promenade, river-bank streets at the mouth, quay and sea walls, beam or arch bridges, a harbour basin with a breakwater and jetties, waterfront measurements and notes, and two waterfront descriptions in the benchmark. Next: an agent run on t05, t07 and t08.
- **Street furniture and squares (done):** lamps, benches, bollards, garden walls, hedges, fences and park railings, and a main square with a fountain, a monument or a market. Next: paths through parks and squares, and more kinds of centrepiece.
- **Next:** human ratings of plan views as an independent check; more district kinds (industrial edges, market squares); larger cities with several historic cores.
- **Measurement and evaluation:** street-graph and block statistics from top-down maps, and a synthetic district benchmark, following the benchmarks of the two generator projects.
