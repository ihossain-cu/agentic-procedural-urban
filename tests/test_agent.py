"""The town planner agent with scripted models: planner, critic loop, revert, overrule, repair, approval."""

import stat
import sys

import anyio
import pytest

from urban.agent.graph import run_nodes
from urban.agent.nodes import AgentSettings, make_nodes
from urban.agent.prompts import Critique, Plan
from urban.agent.tools import McpTools
from urban.mcp_server import create_server
from urban.spec import CitySpec, District
from tests.test_scene_render import FAKE
from tests.test_urban import FAKE_PLANTS

PROMPT = "a riverside market town with a planned grid suburb to the south"


class ScriptedLLM:
    """Answers each schema from its own queue; an entry may be a callable(messages) or (None, error)."""

    def __init__(self, **queues):
        self.queues = {k: list(v) for k, v in queues.items()}
        self.calls = []

    def __call__(self, messages, schema):
        self.calls.append((schema.__name__, messages))
        item = self.queues[schema.__name__].pop(0)
        if isinstance(item, tuple):
            return item
        return (item(messages) if callable(item) else item), None


def spec(**kw):
    return CitySpec(**{"seed": 1, **kw})


class FakeTools:
    """generate_city answers from a table: notes by seed, so the critic's choices have known outcomes."""

    def __init__(self, notes_by_seed):
        self.notes_by_seed, self.calls = notes_by_seed, []

    async def call(self, name, args):
        self.calls.append((name, args))
        if name == "generate_city":
            seed = args["spec"]["seed"]
            m = {"river": True, "river_flow": "east", "bridges": 2, "main_roads": 5, "blocks": 40, "parks": 2,
                 "buildings": 200, "districts": {"south": {"bearing_deg": 270, "junction_angles": 20,
                                                           "right_angle_share": 0.5, "block_scale": 0.8}}}
            return {"ok": True, "run_id": f"run{seed}", "plan_view": PLAN, "notes": self.notes_by_seed[seed],
                    "measurements": m, "stats": {"buildings": 200, "plants": 900, "lots": 150, "faces_in_scene": 1}}
        return {"ok": True, "name": name}


PLAN = None


@pytest.fixture(autouse=True)
def plan_png(tmp_path):
    global PLAN
    from PIL import Image
    PLAN = str(tmp_path / "plan.png")
    Image.new("RGB", (8, 8)).save(PLAN)


def run(llm, tools, settings=None, ask=None, export_name=""):
    nodes = make_nodes(llm, tools, settings or AgentSettings(), ask)
    return anyio.run(run_nodes, nodes, {"prompt": PROMPT, "export_name": export_name})


def test_planner_then_critic_accepts():
    llm = ScriptedLLM(Plan=[Plan(rationale="r", spec=spec())],
                      Critique=[Critique(assessment="fits", matches_description=True, spec=spec())])
    s = run(llm, FakeTools({1: []}))
    assert s["stop_reason"].startswith("critic") and len(s["history"]) == 1 and s["approved"] is False
    assert [c[0] for c in llm.calls] == ["Plan", "Critique"]
    critic_msg = llm.calls[1][1][1]["content"]
    assert any(part.get("type") == "image_url" for part in critic_msg)          # the critic sees the plan view


def test_revision_that_fits_worse_is_reverted():
    llm = ScriptedLLM(Plan=[Plan(rationale="r", spec=spec(seed=1))],
                      Critique=[Critique(assessment="try 2", matches_description=False, spec=spec(seed=2)),
                                Critique(assessment="try 3", matches_description=False, spec=spec(seed=3))])
    s = run(llm, FakeTools({1: ["a"], 2: ["a", "b", "c"], 3: []}))
    assert [h["spec"]["seed"] for h in s["history"]] == [1, 2, 3]
    assert s["reverts"] == 1 and s["best"]["spec"]["seed"] == 3
    assert s["stop_reason"] == "no differences from the specification"
    second_critic_text = llm.calls[2][1][1]["content"][0]["text"]
    assert "reverted" in second_critic_text and '"seed": 1' in second_critic_text   # continues from the best


def test_critic_claiming_a_match_with_notes_left_is_sent_back_once():
    llm = ScriptedLLM(Plan=[Plan(rationale="r", spec=spec(seed=1))],
                      Critique=[Critique(assessment="fine", matches_description=True, spec=spec(seed=1)),
                                Critique(assessment="moved river", matches_description=False, spec=spec(seed=4))])
    s = run(llm, FakeTools({1: ["south district does not read as a grid"], 4: []}))
    assert s["overrules"] == 1 and s["best"]["spec"]["seed"] == 4


def test_invalid_output_is_repaired_and_iterations_are_capped():
    llm = ScriptedLLM(Plan=[(None, "districts.0.direction: invalid"), Plan(rationale="r", spec=spec(seed=1))],
                      Critique=[Critique(assessment=f"t{i}", matches_description=False, spec=spec(seed=10 + i)) for i in range(5)])
    tools = FakeTools({1: ["x"], 10: ["x"], 11: ["x"], 12: ["x"], 13: ["x"]})
    s = run(llm, tools, AgentSettings(max_iterations=2))
    assert s["repairs"] >= 1 and "invalid" in llm.calls[1][1][-1]["content"]
    assert len(s["history"]) == 3 and s["stop_reason"] == "reached 2 revisions"


def test_export_only_after_approval():
    llm = ScriptedLLM(Plan=[Plan(rationale="r", spec=spec())] * 2,
                      Critique=[Critique(assessment="fits", matches_description=True, spec=spec())] * 2)
    tools = FakeTools({1: []})
    s = run(llm, tools, ask=lambda payload: False, export_name="town")
    assert s["approved"] is False and not any(n in ("render_city", "export_city") for n, _ in tools.calls)
    asked = []
    s = run(llm, tools, ask=lambda payload: asked.append(payload) or True, export_name="town")
    assert asked[0]["plan_view"] == PLAN and [n for n, _ in tools.calls][-2:] == ["render_city", "export_city"]


def test_end_to_end_with_the_real_server(tmp_path, monkeypatch):
    exe = tmp_path / "blender"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("BLENDER_PATH", str(exe))
    want = CitySpec(seed=12, main_roads=5, river={"flow": "west-east"},
                    districts=[District(direction="south", character="planned_grid")])
    llm = ScriptedLLM(Plan=[Plan(rationale="grid to the south", spec=want)],
                      Critique=[lambda msgs: Critique(assessment="ok", matches_description=True, spec=want)] * 4)

    async def main():
        async with McpTools.in_process(create_server(tmp_path / "ws", plants=FAKE_PLANTS)) as tools:
            nodes = make_nodes(llm, tools, AgentSettings(), lambda p: True)
            return await run_nodes(nodes, {"prompt": PROMPT, "export_name": "market_town"})

    s = anyio.run(main)
    assert s["best"]["stats"]["buildings"] > 100
    assert s["export_result"]["export"]["ok"] and (tmp_path / "ws" / "exports" / "market_town.json").is_file()
