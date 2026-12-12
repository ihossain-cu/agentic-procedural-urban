"""Planting palettes, seasons and plant hedges (CitySpec.planting, Streetscape.hedges; flora >= 0.7)."""

import math
from collections import Counter

import pytest

from urban import furniture as F
from urban.generate import make_generated_town
from urban.meshes import HEDGE_LENGTHS, hedge_meshes, plant_meshes
from urban.spec import CitySpec, to_town_spec, validate_city
from urban.vegetation import HABITAT, PALETTES


def town(**kw):
    return make_generated_town(to_town_spec(CitySpec.model_validate(kw)))


def plant_species(t):
    return Counter(k.rsplit("_", 1)[0] for k, _ in t.instances if (t.meshes[k].get("source") or {}).get("kind") == "plant")


def test_default_spec_sets_nothing_new():
    ts = to_town_spec(CitySpec())
    assert ts.plant_season is None and ts.wood_mix is None and ts.park_shrubs == {"shrub": 1}
    ts = to_town_spec(CitySpec.model_validate({"streetscape": {"boundaries": "hedges"}}))
    assert "hedges" not in ts.streetscape                    # box hedges: the streetscape dict as before


def test_every_palette_species_exists_and_has_a_habitat():
    from flora.spec import PRESETS
    for name, pal in PALETTES.items():
        for key in ("street_species", "park_mix", "bank_mix", "garden_mix", "park_shrubs", "wood_mix"):
            for sp in pal.get(key, ()):
                assert sp in PRESETS and sp in HABITAT, (name, key, sp)
        if "main_species" in pal:
            assert pal["main_species"] in PRESETS


@pytest.mark.parametrize("palette", ["mediterranean", "orchard"])
def test_palette_changes_the_species_not_the_layout(palette):
    plain, _ = town()
    other, _ = town(planting={"palette": palette})
    pos = lambda t: [(p["x"], p["y"]) for k, p in t.instances if k in t.buildings]
    assert pos(plain) == pos(other)                          # buildings stay where they were
    got = plant_species(other)
    want = set(PALETTES[palette]["park_mix"])
    assert want & set(got)
    if palette == "mediterranean":
        assert {"olive", "cypress"} <= set(got) and "oak" not in got


@pytest.mark.parametrize("palette", ["flowering", "mediterranean"])
def test_palette_on_terrain_without_woodland(palette):
    # riverbank trees on terrain draw from the bank and wood mixes; without woodland the wood species are not
    # in the catalog, which used to raise KeyError ('pine' or 'oak') for these two palettes
    t, _ = town(planting={"palette": palette}, terrain={"kind": "valley", "woodland": "none"})
    assert t.stats["plants"] > 0
    if palette == "mediterranean":
        assert "oak" not in plant_species(t)


def test_season_keeps_the_plants_in_place():
    summer, _ = town()
    autumn, _ = town(planting={"season": "autumn"})
    assert [(k, p) for k, p in summer.instances] == [(k, p) for k, p in autumn.instances]
    leaf = lambda m: next(x["color"] for x in m["materials"] if x["role"] == "leaf")
    assert leaf(autumn.meshes["maple_0"]) != leaf(summer.meshes["maple_0"])
    winter = plant_meshes({"maple": 1}, seed=0, season="winter")["maple_0"]
    assert set(winter["face_materials"]) == {0}              # bare


def test_hedge_meshes_are_stock_lengths():
    ms = hedge_meshes(1.1, 0.8)
    assert len(ms) == len(HEDGE_LENGTHS)
    for L in HEDGE_LENGTHS:
        x0, x1, y0, y1, z0, z1 = ms[f"hedge_{L:.2f}"]["bbox"]
        assert x1 - x0 == pytest.approx(L, abs=1e-6) and y1 - y0 <= 0.8 + 1e-6 and z1 <= 1.1 + 1e-6
        assert len(ms[f"hedge_{L:.2f}"]["faces"]) <= 40


def test_hedge_pieces_cover_a_run():
    a, b = (0.0, 0.0), (7.3, 7.3)
    pieces = F.hedge_pieces(a, b)
    L = math.dist(a, b)
    total = sum(float(k.split("_")[1]) for k, _ in pieces)
    assert abs(total - L) <= 0.125 * len(pieces) + 1e-6
    assert all(p["rotation_deg"] == pytest.approx(45.0) for _, p in pieces)
    assert F.hedge_pieces((0, 0), (0.5, 0)) == []


def test_plant_hedges_replace_box_hedges():
    box, _ = town(streetscape={"boundaries": "hedges"})
    plant, _ = town(streetscape={"boundaries": "hedges", "hedges": "plant"})
    sb, sp = box.stats["streetscape"], plant.stats["streetscape"]
    assert sb["boundary_m"].get("hedge", 0) > 0 and "hedge" not in sp["boundary_m"]
    assert sp["plant_hedge_m"] == sb["boundary_m"]["hedge"]
    hedges = [(k, p) for k, p in plant.instances if k.startswith("hedge_")]
    assert len(hedges) == sp["hedge_pieces"] > 0
    assert len({k for k, _ in hedges}) <= len(HEDGE_LENGTHS)        # shared meshes
    assert all("z" in p for _, p in hedges)
    others = lambda t: [(k, p) for k, p in t.instances if not k.startswith("hedge_")]
    assert others(box) == others(plant)                              # nothing else moves


def test_spec_validation():
    _, errs = validate_city({"planting": {"palette": "tropical"}})
    assert errs and "planting" in errs[0]
    _, errs = validate_city({"streetscape": {"hedges": "leafy"}})
    assert errs
