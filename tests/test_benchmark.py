"""The planning benchmark: intended-point checks, intent judged on the town, and a scripted run."""

import anyio
import pytest

from urban.agent.prompts import Critique, Plan
from urban.agent.tools import McpTools
from urban.benchmark import CASES, ideal_spec, intent_notes, oracle, read, run_benchmark, spec_checks, write
from urban.mcp_server import create_server
from urban.spec import CitySpec
from tests.test_agent import ScriptedLLM
from tests.test_urban import FAKE_PLANTS


def ideal(case, seed=3):
    return ideal_spec(case, seed)


def test_cases_are_well_formed_and_ideal_specs_score_full_marks():
    assert len(CASES) == 20 and len({c["id"] for c in CASES}) == 20
    for case in CASES:
        checks = spec_checks(ideal(case), case["intent"])
        assert all(checks.values()), (case["id"], checks)


def test_checks_catch_planner_mistakes():
    case = CASES[0]                                  # river town with a grid to the south
    wrong = ideal(case)
    wrong["districts"] = [{"direction": "north", "character": "old_town"}, {"direction": "south-west", "character": "planned_grid"}]
    checks = spec_checks(wrong, case["intent"])
    assert checks["district south"] is True          # south-west is within 50 degrees of south
    assert checks["no unrequested grids"] is True    # an extra old-town district is a matter of interpretation
    wrong["districts"].append({"direction": "east", "character": "planned_grid"})
    assert spec_checks(wrong, case["intent"])["no unrequested grids"] is False
    wrong["river"]["present"] = False
    assert spec_checks(wrong, case["intent"])["river"] is False


def test_intent_is_judged_on_the_measured_town():
    m = {"river": True, "river_flow": "north", "bridges": 1, "main_roads": 5, "parks": 2,
         "districts": {"south": {"bearing_deg": 270, "junction_angles": 30, "right_angle_share": 0.1, "block_scale": 0.7,
                                 "blocks": 8, "land_ha": 3.0}}}
    case = CASES[0]
    notes = intent_notes(ideal(case), m, case["intent"])
    assert any("does not read as one" in n for n in notes)
    flow = next(c for c in CASES if c["id"] == "c07")
    assert any("flows north" in n for n in intent_notes(ideal(flow), m, flow["intent"]))


def test_scripted_benchmark_run(tmp_path):
    cases = [c for c in CASES if c["id"] in ("c01", "c02")]

    def factory(case, config):
        spec = CitySpec.model_validate(ideal(case))
        return ScriptedLLM(Plan=[Plan(rationale="r", spec=spec)],
                           Critique=[Critique(assessment="ok", matches_description=True, spec=spec)] * 4)

    async def main():
        async with McpTools.in_process(create_server(tmp_path / "ws", plants=FAKE_PLANTS)) as tools:
            return await run_benchmark(factory, tools, cases, ["full", "planner_only"], tmp_path / "out", log=lambda *_: None)

    rows = anyio.run(main)
    assert len(rows) == 4 and all(r["ok"] and r["planner_score"] == 1.0 for r in rows)
    assert all(r["rounds"] == 0 for r in rows if r["config"] == "planner_only")
    md = (tmp_path / "out" / "summary.md").read_text()
    assert "| full |" in md and "| c02 |" in md
    assert len(read(tmp_path / "out" / "results.csv")) == 4


def test_oracle_runs():
    res = oracle(CASES[:2], seeds=range(1), plants=FAKE_PLANTS)
    assert set(res) == {"c01", "c02"} and all(len(v) == 1 for v in res.values())


def test_terrain_cases_are_a_separate_group():
    from urban.benchmark import GROUPS, TERRAIN_CASES, intended_spec
    assert len(TERRAIN_CASES) == 8 and len(GROUPS["all"]) == 28
    for case in TERRAIN_CASES:
        spec = ideal(case)
        assert all(spec_checks(spec, case["intent"]).values()), case["id"]
        assert spec["terrain"]["kind"] == case["intent"]["terrain"]["kind"]
    harbour = next(c for c in TERRAIN_CASES if c["id"] == "t05")
    wrong = ideal(harbour)
    wrong["terrain"] = {"kind": "rolling", "relief": "moderate", "high_ground": None, "coast": None, "woodland": "none"}
    wrong["river"]["flow"] = "south-north"
    checks = spec_checks(wrong, harbour["intent"])
    assert checks["terrain kind"] is False and checks["coast"] is False
    judged = intended_spec(wrong, harbour["intent"])       # judged against the south coast, keeping a river to the sea
    assert judged.terrain.kind == "coastal" and judged.terrain.coast == "south" and judged.river.flow == "south-north"
    wrong["river"]["flow"] = "west-east"                     # runs along the coast: cleared, the generator picks
    assert intended_spec(wrong, harbour["intent"]).river.flow is None


def test_terrain_oracle_runs():
    from urban.benchmark import TERRAIN_CASES
    res = oracle([c for c in TERRAIN_CASES if c["id"] in ("t02", "t06")], seeds=range(1), plants=FAKE_PLANTS)
    assert res == {"t02": [True], "t06": [True]}


def test_waterfront_points_are_scored_and_judged():
    from urban.benchmark import TERRAIN_CASES, intended_spec
    port = next(c for c in TERRAIN_CASES if c["id"] == "t07")
    spec = ideal(port)
    assert spec["waterfront"]["kind"] == "harbour" and spec["river"]["bridges"] == "arch"
    wrong = ideal(port)
    wrong["waterfront"] = {"kind": "quay"}
    wrong["river"]["bridges"] = "plain"
    checks = spec_checks(wrong, port["intent"])
    assert checks["waterfront"] is False and checks["bridges"] is False
    assert intended_spec(wrong, port["intent"]).waterfront.kind == "harbour"
    hill = ideal(next(c for c in TERRAIN_CASES if c["id"] == "t01"))
    hill["terrain"] = {"kind": "coastal", "coast": "south"}
    hill["waterfront"] = {"kind": "quay"}                 # judged on a hill: the waterfront is dropped, still valid
    assert intended_spec(hill, TERRAIN_CASES[0]["intent"]).waterfront.kind == "none"


def test_waterfront_oracle_runs():
    from urban.benchmark import TERRAIN_CASES
    res = oracle([c for c in TERRAIN_CASES if c["id"] in ("t07", "t08")], seeds=range(1), plants=FAKE_PLANTS)
    assert res == {"t07": [True], "t08": [True]}
