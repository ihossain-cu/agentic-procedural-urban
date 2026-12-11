"""Building types in towns: houses with porches and garages, townhouse rows, and retail land use (strip
malls and shopping plazas behind parking forecourts). All are part of every generated town."""

import itertools
import json
import random

import pytest

from urban.designs import catalog
from urban.generate import PARKING_DEPTH, TownSpec, make_generated_town
from urban.geom2d import point_in_polygon
from urban.measure import measure_town
from urban.spec import CitySpec, to_town_spec
from urban.streets import StreetSettings
from tests.test_generate import _overlap, _shrink
from tests.test_urban import FAKE_PLANTS


def town_hash(town):
    import hashlib
    blob = json.dumps([sorted((k, m["verts"], m["faces"], m["face_materials"], m["materials"])
                              for k, m in town.meshes.items()), town.instances, town.ground], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


@pytest.fixture(scope="module")
def typed_retail():
    return make_generated_town(TownSpec(streets=StreetSettings(), seed=0), plants=FAKE_PLANTS)


def test_catalogue_uses_building_types():
    counts = {"house": 6, "rowhouse": 6, "commercial": 2, "civic": 1, "mall": 2}
    cat = catalog(random.Random(7), counts)
    houses = [s for k, s in cat.items() if k.startswith("house")]
    rows = [s for k, s in cat.items() if k.startswith("rowhouse")]
    malls = [s for k, s in cat.items() if k.startswith("mall")]
    assert all(s.building_type == "house" for s in houses)
    assert all(s.building_type == "townhouse" and s.details[0].party_walls for s in rows)
    assert any(s.details[0].units >= 3 for s in rows)
    assert all(s.building_type == "mall" for s in malls)
    assert catalog(random.Random(7), counts) == cat                      # same seed, same designs


def test_retail_blocks_get_malls_and_parking(typed_retail):
    town, parts = typed_retail
    st = town.stats
    assert st["land_use"].get("retail", 0) >= 1 and st.get("buildings mall", 0) >= 1
    assert st["parking forecourts"] == st["buildings mall"]
    parking = [g for g in town.ground if g.get("role") == "parking"]
    assert len(parking) == st["buildings mall"]
    malls = [c for k, c in town.outlines if k.startswith("mall")]
    for c, p in zip(malls, parking):          # each forecourt runs from the shop front towards the street
        assert p["points"][0] == c[0] and p["points"][1] == c[1]
        depth = ((p["points"][3][0] - c[0][0]) ** 2 + (p["points"][3][1] - c[0][1]) ** 2) ** 0.5
        assert depth == pytest.approx(PARKING_DEPTH - 0.5)
    retail = [b.land for b in parts["blocks"] if parts["use"][b.id] == "retail" and b.land]
    assert all(any(all(point_in_polygon(x, y, l) for x, y in _shrink(c)) for l in retail) for c in malls)


def test_typed_town_has_no_overlaps_and_is_deterministic(typed_retail):
    town, _ = typed_retail
    outlines = [c for _, c in town.outlines]
    for a, b in itertools.combinations(outlines, 2):
        assert not _overlap(a, b)
    again, _ = make_generated_town(TownSpec(streets=StreetSettings(), seed=0), plants=FAKE_PLANTS)
    assert town_hash(again) == town_hash(town)
    json.dumps(town.scene())


def test_retail_leaves_the_rest_of_the_land_use_alone():
    base, bp = make_generated_town(TownSpec(streets=StreetSettings(), seed=0, retail_share=0.0), plants=FAKE_PLANTS)
    shop, sp = make_generated_town(TownSpec(streets=StreetSettings(), seed=0), plants=FAKE_PLANTS)
    changed = {b for b in bp["use"] if bp["use"][b] != sp["use"][b]}
    assert changed and all(sp["use"][b] == "retail" for b in changed)


def test_planned_towns_get_every_type():
    town, parts = make_generated_town(to_town_spec(CitySpec(seed=1)), plants=FAKE_PLANTS)
    kinds = {k.rsplit("_", 1)[0] for k, _ in town.instances if k in town.buildings}
    assert {"house", "rowhouse", "mall"} <= kinds
    assert measure_town(town, parts)["malls"] >= 1
