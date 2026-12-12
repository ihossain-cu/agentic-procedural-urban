"""City specification: what an agent (or a person) asks for, in words a planner would use.

A CitySpec is small and validated, and every field has a description, so an LLM can write one from a
description such as "a market town on a river, with a medieval core and a planned grid suburb to the
south". `to_town_spec` turns it into the generator's settings.

Directions are compass directions on the plan, north up.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

from .generate import TownSpec
from .streets import StreetSettings
from .terrain import RELIEF, TerrainSettings
from .vegetation import PALETTES
from .waterfront import WaterfrontSettings

Direction = Literal["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
Character = Literal["old_town", "suburb", "planned_grid"]

BEARING = {"east": 0, "north-east": 45, "north": 90, "north-west": 135, "west": 180, "south-west": 225,
           "south": 270, "south-east": 315}
REGULARITY = {"old_town": 0.12, "suburb": 0.5, "planned_grid": 0.92}
FLOW = {"west-east": 0, "south-west to north-east": 45, "south-north": 90, "south-east to north-west": 135}
WOODLAND = {"none": 0.0, "some": 0.2, "wooded": 0.45}     # share of the countryside under woods
BLOCKS = {"small": (38.0, 70.0), "medium": (45.0, 85.0), "large": (55.0, 100.0)}   # street spacing core, edge (m)


class District(BaseModel):
    direction: Direction = Field(description="Where the district lies, seen from the town centre.")
    character: Character = Field(description="old_town: short bending streets and small irregular blocks; "
                                             "suburb: longer streets with some wander; "
                                             "planned_grid: streets on a grid aligned with the district's main road.")


class River(BaseModel):
    present: bool = Field(True, description="Whether a river crosses the town.")
    flow: Optional[Literal["west-east", "south-west to north-east", "south-north", "south-east to north-west"]] = Field(
        None, description="Course of the river across the plan; null lets the generator choose.")
    width: float = Field(26.0, ge=10.0, le=70.0, description="Width of the water (m).")
    distance_from_centre: float = Field(0.26, ge=0.15, le=0.45, description="How far the river passes from the "
                                        "old centre, as a fraction of the town radius.")
    bridges: Literal["plain", "beam", "arch"] = Field(
        "plain", description="How the bridges are built. plain: the street simply carried across; beam: a "
                             "concrete deck with parapets on piers; arch: stone arches with parapets. On hilly "
                             "ground (terrain not flat) beam and arch decks are raised over the water; on flat "
                             "ground only the parapets show.")


class Terrain(BaseModel):
    kind: Literal["flat", "rolling", "hill_town", "valley", "coastal"] = Field(
        "flat", description="flat: level ground; rolling: low hills all round; hill_town: the town on a hill, "
                            "its top at high_ground; valley: the river runs along the bottom of a valley and the "
                            "land rises on both sides (needs a river); coastal: the sea on one side (coast), the "
                            "land rising inland from the shore.")
    relief: Literal["gentle", "moderate", "steep"] = Field(
        "moderate", description="How hilly: height range across the town of about 8 m (gentle), 20 m (moderate) "
                                "or 45 m (steep). Ignored when kind is flat.")
    high_ground: Optional[Direction] = Field(
        None, description="hill_town only: where the hill top lies, seen from the town centre; null puts it on "
                          "the old centre.")
    coast: Optional[Direction] = Field(
        None, description="coastal only (and required there): the direction of the sea, seen from the town centre.")
    woodland: Literal["none", "some", "wooded"] = Field(
        "none", description="Woods in the countryside around the town: none, some (about a fifth of it) or wooded "
                            "(nearly half). Adds many trees: use only when the description mentions woods or forest.")

    @model_validator(mode="after")
    def _consistent(self):
        if self.high_ground is not None and self.kind != "hill_town":
            raise ValueError(f"high_ground is only used when kind is hill_town; set it to null or set kind to hill_town "
                             f"(kind is {self.kind})")
        if self.kind == "coastal" and self.coast is None:
            raise ValueError("a coastal town needs coast: the direction of the sea from the centre, e.g. \"south\"")
        if self.coast is not None and self.kind != "coastal":
            raise ValueError(f"coast is only used when kind is coastal; set it to null or set kind to coastal "
                             f"(kind is {self.kind})")
        return self


class Materials(BaseModel):
    style: Literal["flat", "auto", "brick", "stone", "stucco", "timber"] = Field(
        "flat", description="Surface materials for textured (Eevee / Cycles) renders. flat: plain colours, as in "
                            "plan views; auto: each building kind its usual materials (terraces brick and slate, "
                            "houses siding and shingle, shops concrete); brick, stone, stucco or timber (board "
                            "siding): that wall material on every building but the malls. Plan views and the "
                            "measurements never show materials.")
    weathering: Literal["new", "lived_in", "old"] = Field(
        "lived_in", description="How worn surfaces look: grime at the base of walls, streaks, faded colour.")


class Waterfront(BaseModel):
    kind: Literal["none", "promenade", "quay", "harbour"] = Field(
        "none", description="How a coastal town meets the sea. none: the town stops short of the shore; "
                            "promenade: a seafront road along the shore with a walk, a low sea wall and a beach; "
                            "quay: a harbour road along the shore with a paved quay and a stone quay wall into "
                            "deep water; harbour: the same quay plus a sheltered basin in front of part of it, with a "
                            "breakwater and timber jetties (beside the river mouth if there is one). Only for "
                            "terrain.kind coastal.")


class Streetscape(BaseModel):
    furniture: Literal["none", "some", "full"] = Field(
        "none", description="Street furniture. none: bare streets; some: street lamps on the main roads and in "
                            "the old town (cast-iron lanterns in old, organic districts, tall street lights "
                            "elsewhere); full: lamps on every street, benches in parks, on the square and along a "
                            "promenade or quay, bollards round the square, a tree and benches on larger leftover "
                            "plazas.")
    boundaries: Literal["none", "auto", "fences", "hedges", "walls"] = Field(
        "none", description="What runs along the front of house gardens, with a gap for the path to each door; "
                            "parks get railings with any choice but none. auto: low stone walls in old, organic "
                            "districts, hedges and picket fences in suburbs and grids; fences, hedges, walls: "
                            "that one everywhere.")
    hedges: Literal["box", "plant"] = Field(
        "box", description="How garden hedges are drawn: box (plain clipped green blocks, cheapest) or plant "
                           "(clipped hedges with leaves from the plant generator, instanced along each frontage). "
                           "Only matters when boundaries can be hedges.")
    square: Literal["none", "plain", "fountain", "monument", "market"] = Field(
        "none", description="A main square: the old-centre block nearest the centre (1,200-6,500 m2 of land) is "
                            "paved and ringed with trees and lamps instead of built on. plain: just that; "
                            "fountain: a stone fountain in the middle with benches round it; monument: an obelisk "
                            "on steps with benches round it; market: rows of market stalls.")


class Planting(BaseModel):
    palette: Literal["temperate", "flowering", "orchard", "mediterranean", "alpine"] = Field(
        "temperate", description="Which trees and shrubs the town has. temperate: oaks, maples, birches, poplars, "
                                 "willows and pines, as always; flowering: cherry street trees, lilac and hydrangea in "
                                 "gardens and parks; orchard: apple and cherry trees in gardens, parks and woods; "
                                 "mediterranean: olive, cypress and palm streets and parks, pine and olive woods; "
                                 "alpine: spruce and pine parks and woods, birch and maple streets.")
    season: Optional[Literal["spring", "summer", "autumn", "winter"]] = Field(
        None, description="Time of year of every plant: spring blossom, autumn colours, bare deciduous trees in "
                          "winter; null = summer foliage, as before. Lawns and the ground do not change.")


class CitySpec(BaseModel):
    name: str = Field("town", max_length=60)
    radius: float = Field(420.0, ge=200.0, le=900.0, description="Rough radius of the built-up area (m).")
    main_roads: int = Field(5, ge=3, le=7, description="Roads leading out of town from the centre.")
    old_town_size: float = Field(0.3, ge=0.1, le=0.6, description="Radius of the old town as a fraction of the town radius.")
    districts: list[District] = Field(default_factory=list, description="Character of the districts around the old "
                                      "town by direction; directions not listed are chosen at random.")
    river: River = Field(default_factory=River)
    block_size: Literal["small", "medium", "large"] = Field("medium", description="Typical spacing of streets.")
    parks: float = Field(0.08, ge=0.0, le=0.3, description="Share of built blocks given over to parks.")
    terrain: Terrain = Field(default_factory=Terrain, description="Shape of the ground; flat unless the "
                             "description mentions hills, a hill town or a valley.")
    materials: Materials = Field(default_factory=Materials, description="Surface materials; flat unless the "
                                 "description says what the town is built of or asks for textures.")
    waterfront: Waterfront = Field(default_factory=Waterfront, description="The shore of a coastal town; none "
                                   "unless the description mentions a harbour, port, quay, seafront or promenade.")
    streetscape: Streetscape = Field(default_factory=Streetscape, description="Street furniture, garden "
                                     "boundaries and a main square; none unless the description mentions them.")
    planting: Planting = Field(default_factory=Planting, description="Tree and shrub species and the season; "
                               "temperate summer unless the description names a climate, region, orchards, "
                               "blossom or a season.")
    seed: int = Field(0, ge=0, description="Changes the random details, not the plan's character.")

    @model_validator(mode="after")
    def _distinct_directions(self):
        dirs = [d.direction for d in self.districts]
        dup = {d for d in dirs if dirs.count(d) > 1}
        if dup:
            raise ValueError(f"each direction may have only one district; repeated: {sorted(dup)}")
        t = self.terrain
        if t.kind == "coastal" and self.river.present and self.river.flow:
            ok = [f for f, a in FLOW.items() if _axis_gap(a, BEARING[t.coast]) <= 45]
            if self.river.flow not in ok:
                raise ValueError(f"the river must run towards the sea ({t.coast}), not along the coast; "
                                 f"choose river.flow from {ok} or null")
        if self.waterfront.kind != "none" and t.kind != "coastal":
            raise ValueError(f"waterfront.kind {self.waterfront.kind} needs a coast; set terrain.kind to coastal "
                             f"(with terrain.coast) or set waterfront.kind to none (terrain.kind is {t.kind})")
        if self.terrain.kind == "valley" and not self.river.present:
            raise ValueError("terrain.kind valley needs a river along the valley floor; set river.present true, "
                             "or choose terrain.kind rolling")
        return self


def _axis_gap(a_deg: float, b_deg: float) -> float:
    """Angle between two directions taken as lines (0-90 degrees)."""
    d = abs(a_deg - b_deg) % 180
    return min(d, 180 - d)


def validate_city(data: dict) -> tuple[CitySpec | None, list[str]]:
    try:
        return CitySpec.model_validate(data), []
    except ValidationError as e:
        return None, [f"{'.'.join(str(x) for x in err['loc']) or 'spec'}: {err['msg']}" for err in e.errors()]


def to_town_spec(spec: CitySpec) -> TownSpec:
    core, outer = BLOCKS[spec.block_size]
    st = StreetSettings(
        radius=spec.radius,
        main_roads=(spec.main_roads, spec.main_roads),
        river=spec.river.present,
        river_width=spec.river.width,
        core_radius=spec.old_town_size,
        block_core=core,
        block_outer=outer,
        seed=spec.seed,
        district_bearings=tuple((math.radians(BEARING[d.direction]), REGULARITY[d.character]) for d in spec.districts),
        river_angle=(math.radians(FLOW[spec.river.flow]) if spec.river.flow else
                     math.radians(BEARING[spec.terrain.coast]) if spec.terrain.kind == "coastal" else None),
        river_offset=spec.river.distance_from_centre,
    )
    # districts that were not asked for are organic (old town or suburb): a grid appears only where asked
    st.district_regularity = (REGULARITY["old_town"], REGULARITY["suburb"])
    t = spec.terrain
    terrain = None if t.kind == "flat" else TerrainSettings(
        kind=t.kind, relief=RELIEF[t.relief],
        high_ground=math.radians(BEARING[t.high_ground]) if t.high_ground else None,
        coast=math.radians(BEARING[t.coast]) if t.coast else None,
        woodland=WOODLAND[t.woodland])
    mats = None if spec.materials.style == "flat" else spec.materials.model_dump()
    wf = None if spec.waterfront.kind == "none" else WaterfrontSettings(kind=spec.waterfront.kind)
    bridges = None if spec.river.bridges == "plain" or not spec.river.present else spec.river.bridges
    sc = spec.streetscape.model_dump()
    streetscape = None if sc == Streetscape().model_dump() else sc
    if streetscape is not None and streetscape["hedges"] == "box":
        streetscape.pop("hedges")                # as before plant hedges existed
    plants = dict(PALETTES[spec.planting.palette])
    if spec.planting.season:
        plants["plant_season"] = spec.planting.season
    return TownSpec(streets=st, park_share=spec.parks, seed=spec.seed, terrain=terrain, materials=mats, waterfront=wf,
                    bridges=bridges, streetscape=streetscape, **plants)


def direction_of(bearing_rad: float) -> str:
    deg = math.degrees(bearing_rad) % 360
    return min(BEARING, key=lambda k: min(abs(deg - BEARING[k]), 360 - abs(deg - BEARING[k])))
