"""City specifications, measurements against them, and the MCP server (stand-in plants and Blender)."""

import json
from collections import Counter

import anyio
import pytest
from mcp import Client

from urban.generate import make_generated_town
from urban.measure import compare_to_spec, district_notes, measure_town
from urban.mcp_server import create_server
from urban.spec import CitySpec, District, to_town_spec, validate_city
from tests.test_urban import FAKE_PLANTS

DIRS = ["north", "east", "south", "west"]


def test_spec_validation_messages():
    spec, errs = validate_city({"radius": 50, "districts": [{"direction": "north", "character": "old_town"},
                                                            {"direction": "north", "character": "suburb"}]})
    assert spec is None and any("radius" in e for e in errs)
    spec, errs = validate_city({"districts": [{"direction": "north", "character": "old_town"},
                                              {"direction": "north", "character": "suburb"}]})
    assert spec is None and "repeated" in errs[0]
    spec, errs = validate_city({"districts": [{"direction": "up", "character": "old_town"}]})
    assert spec is None and "districts.0.direction" in errs[0]


def test_spec_maps_to_generator_settings():
    spec = CitySpec(radius=500, main_roads=6, block_size="large", river={"flow": "south-north", "width": 40},
                    districts=[District(direction="south", character="planned_grid")], seed=4)
    t = to_town_spec(spec)
    assert t.streets.radius == 500 and t.streets.main_roads == (6, 6) and t.streets.river_width == 40
    assert t.streets.district_bearings[0][1] > 0.9 and t.seed == 4 and t.streets.block_core == 55


def _measure(spec):
    town, parts = make_generated_town(to_town_spec(spec), plants=FAKE_PLANTS)
    return measure_town(town, parts)


def test_requested_characters_show_in_the_measurements():
    """Asked-for characters are generated (few notes); a mismatched request is noticed (many notes)."""
    right, wrong, judged = Counter(), Counter(), Counter()
    for seed in range(8):
        for ch, other in (("old_town", "planned_grid"), ("planned_grid", "old_town"), ("suburb", "planned_grid")):
            spec = CitySpec(seed=seed, main_roads=4, river={"present": False},
                            districts=[District(direction=d, character=ch) for d in DIRS])
            m = _measure(spec)
            for d, v in m["districts"].items():
                if v["junction_angles"] >= 6 and v["block_scale"] is not None:
                    judged[ch] += 1
                    right[ch] += bool(district_notes(d, ch, v))
                    wrong[ch] += bool(district_notes(d, other, v))
    for ch in judged:
        assert right[ch] / judged[ch] <= 0.2, (ch, right, judged)
    assert wrong["old_town"] / judged["old_town"] >= 0.8          # an organic district is not a planned grid
    assert wrong["planned_grid"] / judged["planned_grid"] >= 0.6  # a grid is not an old town


def test_river_main_roads_and_parks_are_checked():
    spec = CitySpec(seed=2, main_roads=5, river={"flow": "west-east"})
    m = _measure(spec)
    assert m["river"] and m["bridges"] >= 1 and m["main_roads"] == 5 and m["river_flow"] in ("east", "west")
    assert compare_to_spec(spec, m) == [] or all("district" in n for n in compare_to_spec(spec, m))
    assert any("6 main roads" in n or "main roads instead" in n for n in compare_to_spec(spec.model_copy(update={"main_roads": 6}), m))


def call(server, tool, args):
    async def main():
        async with Client(server) as c:
            res = await c.call_tool(tool, args)
            return json.loads("".join(getattr(x, "text", "") for x in res.content))
    return anyio.run(main)


def test_mcp_server(tmp_path):
    server = create_server(tmp_path, plants=FAKE_PLANTS)

    async def tools():
        async with Client(server) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}
    t = anyio.run(tools)
    assert set(t) == {"get_city_schema", "validate_city", "generate_city", "render_city", "export_city"}
    assert t["export_city"].destructive_hint is True and t["get_city_schema"].read_only_hint is True
    assert "districts" in call(server, "get_city_schema", {})["properties"]
    assert call(server, "validate_city", {"spec": {"main_roads": 12}})["ok"] is False
    out = call(server, "generate_city", {"spec": {"seed": 1, "districts": [{"direction": "south", "character": "planned_grid"}]},
                                         "plan_size": 400})
    assert out["ok"] and (tmp_path / "runs" / out["run_id"] / "plan.png").is_file()
    assert out["stats"]["buildings"] > 50 and "districts" in out["measurements"] and isinstance(out["notes"], list)
    assert call(server, "render_city", {"run_id": "nope"})["ok"] is False
    assert call(server, "export_city", {"run_id": out["run_id"], "name": "../x"})["ok"] is False


def test_grids_appear_only_where_asked():
    """Districts not in the specification are organic; a stray grid would be reported."""
    stray = 0
    for seed in range(8):
        spec = CitySpec(seed=seed, districts=[District(direction="south", character="planned_grid")])
        assert to_town_spec(spec).streets.district_regularity == (0.12, 0.5)
        m = _measure(spec)
        stray += any("although no grid was asked" in n for n in compare_to_spec(spec, m))
    assert stray <= 1
    fake = {"river": True, "bridges": 1, "main_roads": 5, "parks": 2,
            "districts": {"north-west": {"bearing_deg": 140, "junction_angles": 30, "right_angle_share": 0.55, "block_scale": 0.8}}}
    notes = compare_to_spec(CitySpec(main_roads=5, districts=[District(direction="south", character="planned_grid")]), fake)
    assert any("north-west district reads as a grid" in n for n in notes)
