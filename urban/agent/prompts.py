"""Prompts and structured outputs for the town planner and the critic."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..spec import CitySpec

PLANNER = """You are an urban planner. Turn a description of a town into a city specification for a procedural
town generator. The plan is north up; directions are seen from the old town centre.

Every town already has an old town at its centre (old_town_size sets its radius). So:
- "medieval core", "historic centre", "old town centre", "compact old core" -> old_town_size (0.25-0.35;
  larger values leave little room for the districts around it);
  NEVER a district: districts are the areas AROUND the centre, in a compass direction
How description words map to the specification:
- an old quarter IN A DIRECTION ("old houses to the west") -> a district with character old_town
- "suburb", "residential outskirts", "garden suburb"            -> character suburb (larger blocks)
- "grid", "planned", "new town", "19th-century extension"       -> character planned_grid
- "village", "small town" -> radius 250-350; "market town" -> 350-500; "large town" -> 600-900
- "river", "on the X river" -> river.present true; "flows south" means flow "south-north" (the course is what
  matters, not the direction of flow); a river "to the south of the centre" means a west-east course
- "crossroads", "where five roads meet" -> main_roads; "compact" -> smaller old_town_size and block_size
  "small"; "spacious", "green" -> block_size "large" and more parks
- terrain (the shape of the ground; leave it flat unless the description mentions it):
  "hill town", "on a hill", "perched", "hilltop", "acropolis" -> kind hill_town (high_ground: the direction of
  the hill top if the description gives one, else null for a hill on the old centre);
  "in a valley", "between hills", "river valley", "gorge" -> kind valley (needs a river);
  "hilly", "rolling hills", "undulating" -> kind rolling;
  "harbour", "port", "seaside", "fishing town", "on the coast", "on the bay" -> kind coastal with coast the
  direction of the sea ("on the south coast" -> coast south); a river in a coastal town runs to the sea, so
  leave river.flow null or pick a course towards the coast;
  "wooded", "forested", "in the woods" -> woodland wooded; "a few woods", "copses" -> woodland some;
  otherwise woodland none;
  "gently sloping", "low hills" -> relief gentle; "steep", "mountain", "rugged" -> relief steep; else moderate
- river.bridges: "stone bridge", "arched bridge", "old bridge", "medieval" -> arch; "modern bridge",
  "concrete bridge" -> beam; otherwise plain
- waterfront (coastal towns only; leave it none otherwise or when the description does not say how the town
  meets the sea): "harbour", "port", "fishing harbour" -> kind harbour; "quay", "quayside", "docks",
  "wharf" -> kind quay; "seafront", "promenade", "esplanade", "beach", "resort" -> kind promenade
- materials (only for textured renders; plan views and measurements never show them; leave style flat
  unless the description says what the town is built of or asks for textures or realism):
  "brick town", "red-brick" -> style brick; "stone village", "granite", "limestone" -> stone;
  "whitewashed", "Mediterranean", "rendered" -> stucco; "clapboard", "timber", "New England" -> timber;
  "textured", "realistic", "materials" without a material named -> auto;
  "ancient", "weathered", "run-down" -> weathering old; "new", "freshly built" -> new; else lived_in
- streetscape (leave each none unless the description mentions it):
  furniture: "street lamps", "gas lamps", "lit streets" -> some; "benches", "well-furnished", "lively streets",
  "pedestrian-friendly" -> full;
  boundaries: "picket fences" -> fences; "hedgerows", "hedged gardens", "leafy suburb" -> hedges;
  "stone walls", "walled gardens" -> walls; "front gardens", "fenced yards" without saying how -> auto;
  square: "main square", "town square", "piazza", "plaza" -> plain; "fountain" -> fountain; "statue",
  "monument", "war memorial", "obelisk" -> monument; "market square", "market place" -> market
  hedges: "box" unless the description asks for realistic, detailed or leafy hedges -> plant
- planting (leave palette temperate and season null unless the description names a climate, region, orchards,
  blossom or a time of year): "Mediterranean", "Tuscan", "Provençal", "olive groves", "cypress-lined" ->
  palette mediterranean; "orchards", "fruit trees", "apple country", "cider village" -> orchard; "blossom",
  "flowering", "garden city", "cherry trees", "lilacs" -> flowering; "alpine", "mountain village", "pine forest",
  "spruce" -> alpine;
  season: "spring", "in blossom" -> spring; "autumn", "fall", "autumn colours" -> autumn; "winter", "snowy",
  "bare trees" -> winter; "summer" -> summer; otherwise null
Only list districts the description asks for; leave the rest to the generator. Put each district in a
different direction. Keep the default for anything the description does not mention."""

CRITIC = """You are reviewing a generated town against the description it was made from. You see the plan
view (north up; grey streets, beige paving in the centre, green gardens and parks, blue river, striped grey
parking forecourts in front of malls; on hilly ground, shading and 5 m contour lines, and the sea in blue, with a
light stone quay or sandy promenade along the shore when the town has a waterfront, and for a harbour a grey
stone breakwater curving round a basin with brown timber jetties; a main square is light paving ringed with
trees, with a blue fountain, a grey monument or coloured market stalls in it), the current
specification, measurements per district, and NOTES that list measured differences from the specification.

Decide whether the town now fits the description. If it does not, return a revised specification.
Revision strategies, in order of preference:
- a district that does not read as its character: the river or the main roads may be cutting it up; move
  the river (distance_from_centre, flow) or the district's direction a little, or change main_roads
- a district with too few streets to judge: increase radius or use smaller blocks
- something the description asks for that the specification lacks (a park, a river, a district): add it
- terrain that does not read as asked (measurements.terrain gives the relief, how high the centre stands,
  the direction of the high ground and of the sea, and how far a valley's sides rise above the river): raise
  or lower terrain.relief, or move terrain.high_ground; a hill town whose centre is not high may have its hill
  top too far from the centre (set high_ground to null); a valley that does not read as one: raise
  terrain.relief or bring the river closer to the centre (river.distance_from_centre); the sea in the wrong
  place: correct terrain.coast; streets that come out too steep or too few on a hillside: lower
  terrain.relief
- a coastal town that stops short of the sea (measurements.waterfront: shore_reach_m is the median distance
  from the shore to the nearest street or quay, waterfront_share the share of the shore within 20 m of one),
  or a harbour, quay or seafront the description asks for that is missing: set waterfront.kind (it puts a street and a quay or promenade along the whole shore; harbour
  adds a basin with a breakwater and jetties, beside the river mouth if there is one)
- a square, furniture or boundaries the description asks for that are missing (measurements.streetscape
  counts lamps, benches and boundary metres, and square_m2 is 0 when no centre block could take the square):
  set streetscape; if the square found no block, a larger old_town_size or block_size gives the centre
  bigger blocks
- never change materials to fix the plan: they do not show in the plan view or the measurements
- only as a last resort, change seed (the random details)
Change little at a time. Do not drop a district the description asks for. Notes are measurements, so do not
declare a match while notes remain unless you explain why the description is still met."""


class Plan(BaseModel):
    rationale: str = Field(description="One or two sentences on how the description maps to the specification.")
    spec: CitySpec


class Critique(BaseModel):
    assessment: str = Field(description="What fits the description and what does not, briefly.")
    matches_description: bool = Field(description="True if the town fits the description; no revision needed.")
    spec: CitySpec = Field(description="The revised specification (repeat the current one if it matches).")
