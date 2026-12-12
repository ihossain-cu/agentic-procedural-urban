"""Benchmark for the planning agents: descriptions with the specification each should produce.

    python -m urban.benchmark run --configs full planner_only           # all cases, both configs
    python -m urban.benchmark run --configs full --limit 5              # quick look
    python -m urban.benchmark report eval/results/results.csv           # rebuild the tables
    python -m urban.benchmark oracle --seeds 5                          # ceiling: the reference specifications

For every case and config it records:
  planner score   share of the intended points the planner's specification gets right (town size, roads,
                  river, each district's direction and character, no unwanted districts, ...)
  final score     the same for the specification the session ended with
  intent met      whether the final TOWN fits the intended specification, by the same measurements the
                  critic sees (a district in the right direction reading as the right character, river,
                  roads, parks, no stray grids)
  rounds, reverts, repairs, seconds

Configs: full (planner + critic, up to 3 revisions) and planner_only (no critic).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import time
from pathlib import Path

from .agent.graph import run_nodes
from .agent.nodes import AgentSettings, make_nodes
from .geom2d import angle_diff
from .measure import compare_to_spec
from .spec import BEARING, FLOW, CitySpec, District, _axis_gap

CONFIGS = {"full": {"max_iterations": 3}, "planner_only": {"max_iterations": 0}}

GRID, OLD, SUB = "planned_grid", "old_town", "suburb"
CASES = [
    {"id": "c01", "prompt": "a riverside market town with a medieval core and a planned grid suburb to the south",
     "intent": {"river": True, "radius": (350, 520), "districts": {"south": GRID}}},
    {"id": "c02", "prompt": "a small village where three roads meet, with no river",
     "intent": {"river": False, "radius": (200, 360), "main_roads": 3}},
    {"id": "c03", "prompt": "a large town on a river with a planned grid extension to the east and suburbs to the west",
     "intent": {"river": True, "radius": (580, 900), "districts": {"east": GRID, "west": SUB}}},
    {"id": "c04", "prompt": "a compact old market town on a river, with old houses spreading to the north",
     "intent": {"river": True, "districts": {"north": OLD}, "block_size": "small"}},
    {"id": "c05", "prompt": "a green garden-suburb town with spacious blocks and plenty of parks, no river",
     "intent": {"river": False, "block_size": "large", "parks_min": 0.12}},
    {"id": "c06", "prompt": "a crossroads town where four roads meet, with a planned grid to the north-east",
     "intent": {"main_roads": 4, "districts": {"north-east": GRID}}},
    {"id": "c07", "prompt": "a river town where the river runs west to east, just south of the old centre",
     "intent": {"river": True, "river_flow": "west-east"}},
    {"id": "c08", "prompt": "a market town with five roads leading out, a grid district to the west and a suburb to the south-east",
     "intent": {"main_roads": 5, "districts": {"west": GRID, "south-east": SUB}}},
    {"id": "c09", "prompt": "a small village of winding lanes all round its little centre, no river",
     "intent": {"river": False, "radius": (200, 360), "no_grid": True}},
    {"id": "c10", "prompt": "a nineteenth-century railway town: planned grids to the north and to the south of a small old core",
     "intent": {"districts": {"north": GRID, "south": GRID}, "old_town_max": 0.3}},
    {"id": "c11", "prompt": "a town on a wide river, about fifty metres across, with an old quarter to the west",
     "intent": {"river": True, "river_width": (40, 60), "districts": {"west": OLD}}},
    {"id": "c12", "prompt": "a large town with six roads leading out and suburbs to the north and to the east",
     "intent": {"radius": (580, 900), "main_roads": 6, "districts": {"north": SUB, "east": SUB}}},
    {"id": "c13", "prompt": "a riverside village",
     "intent": {"river": True, "radius": (200, 360)}},
    {"id": "c14", "prompt": "a planned new town: grids to the east, south and west of a small centre, no river",
     "intent": {"river": False, "districts": {"east": GRID, "south": GRID, "west": GRID}, "old_town_max": 0.3}},
    {"id": "c15", "prompt": "a market town with a river running north to south, east of the centre, and a grid suburb to the west",
     "intent": {"river": True, "river_flow": "south-north", "districts": {"west": GRID}}},
    {"id": "c16", "prompt": "a compact town of small blocks with an old quarter to the south",
     "intent": {"block_size": "small", "districts": {"south": OLD}}},
    {"id": "c17", "prompt": "a medium-sized town crossed by a river, with suburbs to the north-west and a planned grid to the south-east",
     "intent": {"river": True, "districts": {"north-west": SUB, "south-east": GRID}}},
    {"id": "c18", "prompt": "a town where seven roads meet at the market square",
     "intent": {"main_roads": 7}},
    {"id": "c19", "prompt": "a spacious, leafy town on a river with a planned grid district to the north",
     "intent": {"river": True, "block_size": "large", "districts": {"north": GRID}}},
    {"id": "c20", "prompt": "a large old town of winding medieval streets in every direction, with no planned areas, and a river through it",
     "intent": {"river": True, "radius": (580, 900), "no_grid": True}},
]
# Terrain descriptions, kept as their own group so the 20 town cases and their reported numbers stay as they were.
# t07 and t08 (and t05's waterfront point) came with waterfronts.
TERRAIN_CASES = [
    {"id": "t01", "prompt": "a hill town crowned by its old market place, with a river in the valley below",
     "intent": {"river": True, "terrain": {"kind": "hill_town"}}},
    {"id": "t02", "prompt": "a steep hill town climbing towards a castle hill to the north, with no river",
     "intent": {"river": False, "terrain": {"kind": "hill_town", "relief": "steep", "high_ground": "north"}}},
    {"id": "t03", "prompt": "a market town along a broad river valley, the land rising gently on both sides",
     "intent": {"river": True, "terrain": {"kind": "valley", "relief": "gentle"}}},
    {"id": "t04", "prompt": "a mill town in a steep, wooded river valley",
     "intent": {"river": True, "terrain": {"kind": "valley", "relief": "steep", "woodland": True}}},
    {"id": "t05", "prompt": "a harbour town on the south coast, where a river meets the sea",
     "intent": {"river": True, "terrain": {"kind": "coastal", "coast": "south"}, "waterfront": "harbour"}},
    {"id": "t06", "prompt": "a seaside town looking east over the sea, with no river",
     "intent": {"river": False, "terrain": {"kind": "coastal", "coast": "east"}}},
    {"id": "t07", "prompt": "a fishing port on the west coast with a harbour, where a river crossed by old stone bridges reaches the sea",
     "intent": {"river": True, "terrain": {"kind": "coastal", "coast": "west"}, "waterfront": "harbour", "bridges": "arch"}},
    {"id": "t08", "prompt": "a seaside resort facing south, with a long promenade above a sandy beach and no river",
     "intent": {"river": False, "terrain": {"kind": "coastal", "coast": "south"}, "waterfront": "promenade"}},
]
GROUPS = {"towns": CASES, "terrain": TERRAIN_CASES, "all": CASES + TERRAIN_CASES}


def _near(a: str, b: str, tol: float = 50.0) -> bool:
    return angle_diff(math.radians(BEARING[a]), math.radians(BEARING[b])) <= math.radians(tol)


def spec_checks(spec: dict, intent: dict) -> dict[str, bool]:
    """Each intended point, right or wrong, for one specification."""
    out = {}
    if "river" in intent:
        out["river"] = spec["river"]["present"] == intent["river"]
    if "river_flow" in intent:
        out["river_flow"] = spec["river"]["present"] and spec["river"]["flow"] == intent["river_flow"]
    if "river_width" in intent:
        lo, hi = intent["river_width"]
        out["river_width"] = lo <= spec["river"]["width"] <= hi
    if "radius" in intent:
        lo, hi = intent["radius"]
        out["radius"] = lo <= spec["radius"] <= hi
    if "main_roads" in intent:
        out["main_roads"] = spec["main_roads"] == intent["main_roads"]
    if "block_size" in intent:
        out["block_size"] = spec["block_size"] == intent["block_size"]
    if "parks_min" in intent:
        out["parks"] = spec["parks"] >= intent["parks_min"]
    if "old_town_max" in intent:
        out["old_town_size"] = spec["old_town_size"] <= intent["old_town_max"]
    got = {d["direction"]: d["character"] for d in spec["districts"]}
    for direction, character in intent.get("districts", {}).items():
        out[f"district {direction}"] = any(_near(d, direction) and c == character for d, c in got.items())
    # extra districts are a matter of interpretation ("winding lanes all round" may well list old-town
    # districts in every direction); only an unrequested GRID changes the town's character
    wanted = intent.get("districts", {})
    stray = [d for d, c in got.items() if c == GRID and not any(_near(d, w) and wanted[w] == GRID for w in wanted)]
    out["no unrequested grids"] = not stray
    if intent.get("no_grid"):
        out["no grid"] = GRID not in got.values()
    if "terrain" in intent:
        want, t = intent["terrain"], spec.get("terrain") or {"kind": "flat"}
        out["terrain kind"] = t["kind"] == want["kind"]
        if "relief" in want:
            out["relief"] = t["kind"] == want["kind"] and t.get("relief", "moderate") == want["relief"]
        if "high_ground" in want:
            out["high ground"] = bool(t.get("high_ground")) and _near(t["high_ground"], want["high_ground"])
        if "coast" in want:
            out["coast"] = bool(t.get("coast")) and _near(t["coast"], want["coast"])
        if want.get("woodland"):
            out["woodland"] = t.get("woodland", "none") != "none"
    if "waterfront" in intent:
        out["waterfront"] = (spec.get("waterfront") or {}).get("kind", "none") == intent["waterfront"]
    if "bridges" in intent:
        out["bridges"] = spec["river"].get("bridges", "plain") == intent["bridges"]
    return out


def intended_spec(final: dict, intent: dict) -> CitySpec:
    """The final specification with the intended districts and river put back: what the town is judged against."""
    data = json.loads(json.dumps(final))
    data["districts"] = [{"direction": d, "character": c} for d, c in intent.get("districts", {}).items()]
    if "river" in intent:
        data["river"]["present"] = intent["river"]
    if "main_roads" in intent:
        data["main_roads"] = intent["main_roads"]
    data["parks"] = intent.get("parks_min", 0.0)        # parks count only where the description asks for them
    if "terrain" in intent:
        want = {k: v for k, v in intent["terrain"].items() if k != "woodland"}
        t = dict(data.get("terrain") or {})
        if t.get("kind") != want["kind"]:
            t.update(high_ground=None, coast=None)
        t.update(want)
        data["terrain"] = t
        if t["kind"] == "coastal" and data["river"].get("flow"):
            ok = [f for f, a in FLOW.items() if _axis_gap(a, BEARING[t["coast"]]) <= 45]
            if data["river"]["flow"] not in ok:
                data["river"]["flow"] = None          # judged against the intended coast, the river runs to the sea
    if "waterfront" in intent:
        data["waterfront"] = {"kind": intent["waterfront"]}
    elif (data.get("terrain") or {}).get("kind") != "coastal":
        data["waterfront"] = {"kind": "none"}         # judged on ground without a coast: no waterfront to judge
    return CitySpec.model_validate(data)


def intent_notes(final_spec: dict, measurements: dict, intent: dict) -> list[str]:
    notes = compare_to_spec(intended_spec(final_spec, intent), measurements)
    if "river_flow" in intent and measurements.get("river"):
        want = {"west-east": ("east", "west"), "south-north": ("north", "south"),
                "south-west to north-east": ("north-east", "south-west"),
                "south-east to north-west": ("north-west", "south-east")}[intent["river_flow"]]
        if measurements["river_flow"] not in want:
            notes.append(f"The river flows {measurements['river_flow']}, not {intent['river_flow']}.")
    return notes


def ideal_spec(case: dict, seed: int = 0) -> dict:
    """A specification that meets every intended point of a case (the reference answer)."""
    it = case["intent"]
    data = {"seed": seed, "districts": [{"direction": d, "character": c} for d, c in it.get("districts", {}).items()]}
    if "radius" in it:
        data["radius"] = sum(it["radius"]) / 2
    for k in ("main_roads", "block_size"):
        if k in it:
            data[k] = it[k]
    if "parks_min" in it:
        data["parks"] = it["parks_min"] + 0.02
    if "old_town_max" in it:
        data["old_town_size"] = it["old_town_max"] - 0.03
    river = {"present": it.get("river", True)}
    if "river_flow" in it:
        river["flow"] = it["river_flow"]
    if "river_width" in it:
        river["width"] = sum(it["river_width"]) / 2
    data["river"] = river
    if "terrain" in it:
        t = dict(it["terrain"])
        if t.pop("woodland", False):
            t["woodland"] = "wooded"
        data["terrain"] = t
    if "waterfront" in it:
        data["waterfront"] = {"kind": it["waterfront"]}
    if "bridges" in it:
        river["bridges"] = it["bridges"]
    return CitySpec.model_validate(data).model_dump(mode="json")


def oracle(cases=CASES, seeds=range(3), plants=None) -> dict:
    """How often the reference specification itself yields a town that meets the intent, by seed: the
    ceiling a planner without a critic can reach, and the room a critic has to work in."""
    from .generate import make_generated_town
    from .measure import measure_town
    from .spec import to_town_spec

    out = {}
    for case in cases:
        met = []
        for seed in seeds:
            spec = ideal_spec(case, seed)
            town, parts = make_generated_town(to_town_spec(CitySpec.model_validate(spec)), plants=plants)
            met.append(not intent_notes(spec, measure_town(town, parts), case["intent"]))
        out[case["id"]] = met
    return out


async def run_case(llm, tools, case: dict, config: str) -> dict:
    t0 = time.time()
    nodes = make_nodes(llm, tools, AgentSettings(render=False, **CONFIGS[config]), None)
    row = {"id": case["id"], "config": config, "prompt": case["prompt"]}
    try:
        s = await run_nodes(nodes, {"prompt": case["prompt"], "export_name": ""})
    except Exception as e:
        return {**row, "ok": False, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    first, best = s["history"][0], s["best"]
    row["planner_spec"] = json.dumps(first["spec"])
    pc, fc = spec_checks(first["spec"], case["intent"]), spec_checks(best["spec"], case["intent"])
    notes = intent_notes(best["spec"], best["measurements"], case["intent"])
    return {**row, "ok": True, "planner_spec": row["planner_spec"],
            "planner_score": round(sum(pc.values()) / len(pc), 3), "final_score": round(sum(fc.values()) / len(fc), 3),
            "planner_misses": "; ".join(k for k, v in pc.items() if not v),
            "final_misses": "; ".join(k for k, v in fc.items() if not v),
            "intent_met": not notes, "intent_notes": " | ".join(notes), "own_notes": len(best["notes"]),
            "rounds": len(s["history"]) - 1, "reverts": s.get("reverts", 0), "repairs": s.get("repairs", 0),
            "stop_reason": s.get("stop_reason", ""), "seconds": round(time.time() - t0, 1),
            "final_spec": json.dumps(best["spec"])}


FIELDS = ["id", "config", "ok", "planner_score", "final_score", "intent_met", "rounds", "reverts", "repairs",
          "own_notes", "seconds", "planner_misses", "final_misses", "intent_notes", "stop_reason", "error", "prompt",
          "planner_spec", "final_spec"]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def report(rows: list[dict]) -> str:
    configs = list(dict.fromkeys(r["config"] for r in rows))
    lines = [f"# Planning benchmark: {len({r['id'] for r in rows})} descriptions x {len(configs)} configs", "",
             "planner/final score = share of intended points right in the planner's / final specification; "
             "intent met = the final town measures as the intended specification.", "",
             "| Config | Done | Planner score | Final score | Intent met | Rounds | Reverts | Time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        ok = [r for r in rs if r["ok"]]
        f = lambda k, fmt: format(_mean([float(r[k]) for r in ok]), fmt) if ok else "–"
        lines.append(f"| {c} | {len(ok)}/{len(rs)} | {f('planner_score', '.2f')} | {f('final_score', '.2f')} | "
                     f"{f('intent_met', '.0%')} | {f('rounds', '.1f')} | {f('reverts', '.1f')} | {f('seconds', '.0f')} |")
    lines += ["", "## Per description", "", "| Case | " + " | ".join(configs) + " | Misses (full) |",
              "|---|" + "---|" * (len(configs) + 1)]
    for cid in dict.fromkeys(r["id"] for r in rows):
        cells, miss = [], ""
        for c in configs:
            r = next((r for r in rows if r["id"] == cid and r["config"] == c), None)
            cells.append("–" if not r or not r["ok"] else ("met" if r["intent_met"] else "not met") + f" ({float(r['final_score']):.2f})")
            if r and r["ok"] and c == "full":
                miss = "; ".join(x for x in (r["final_misses"], r["intent_notes"][:120]) if x)
        lines.append(f"| {cid} | " + " | ".join(cells) + f" | {miss} |")
    failed = [r for r in rows if not r["ok"]]
    if failed:
        lines += ["", "## Failed sessions", ""] + [f"- {r['id']} ({r['config']}): {r['error']}" for r in failed]
    return "\n".join(lines) + "\n"


def write(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.md").write_text(report(rows))


def read(path: Path) -> list[dict]:
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["ok"] = r["ok"] == "True"
        r["intent_met"] = r.get("intent_met") == "True"
    return rows


async def run_benchmark(llm_factory, tools, cases, configs, out: Path | None = None, log=print) -> list[dict]:
    rows = []
    for case in cases:
        for config in configs:
            row = await run_case(llm_factory(case, config), tools, case, config)
            rows.append(row)
            log(f"{case['id']} {config:12s} " + (f"planner {row['planner_score']:.2f} final {row['final_score']:.2f} "
                                                 f"intent {'met' if row['intent_met'] else 'NOT met'} rounds {row['rounds']} "
                                                 f"{row['seconds']}s" if row["ok"] else f"FAILED {row['error']}"))
            if out:
                write(rows, out)
    return rows


async def _main_async(args):
    from .agent.cli import load_dotenv
    from .agent.llm import OpenAIStructuredLLM
    from .agent.tools import McpTools

    load_dotenv()
    llm = OpenAIStructuredLLM()
    cases = [c for c in GROUPS[args.group] if not args.cases or c["id"] in args.cases][: args.limit or None]
    print(f"{len(cases)} descriptions x {len(args.configs)} configs, model {llm.model_name}")
    async with McpTools.stdio(Path(args.workspace)) as tools:
        rows = await run_benchmark(lambda c, k: llm, tools, cases, args.configs, Path(args.out))
    print("\n" + report(rows))


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark the planning agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--configs", nargs="+", default=["full", "planner_only"], choices=list(CONFIGS))
    r.add_argument("--cases", nargs="*")
    r.add_argument("--group", default="towns", choices=list(GROUPS), help="towns: the 20 town cases; terrain: the 8 terrain cases")
    r.add_argument("--limit", type=int)
    r.add_argument("--out", default="eval/results")
    r.add_argument("--workspace", default="workspace")
    o = sub.add_parser("oracle", help="how often the reference specification meets the intent (no LLM)")
    o.add_argument("--seeds", type=int, default=5)
    o.add_argument("--group", default="towns", choices=list(GROUPS))
    rep = sub.add_parser("report")
    rep.add_argument("csv", nargs="?", default="eval/results/results.csv")
    args = p.parse_args()
    if args.cmd == "run":
        asyncio.run(_main_async(args))
    elif args.cmd == "oracle":
        res = oracle(GROUPS[args.group], seeds=range(args.seeds))
        for cid, met in res.items():
            print(f"{cid}: {sum(met)}/{len(met)}")
        total = sum(map(sum, res.values())), sum(map(len, res.values()))
        print(f"reference specifications meet the intent in {total[0]}/{total[1]} towns ({total[0] / total[1]:.0%})")
    else:
        print(report(read(Path(args.csv))))


if __name__ == "__main__":
    main()
