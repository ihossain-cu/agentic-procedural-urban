"""Agent nodes: planner -> generate -> critic (-> generate ...) -> approval -> exporter.

Every generation, render and export goes through the MCP tools. The critic works from measured notes,
not just from looking at the plan: a revision that makes the town fit WORSE (more notes) is reverted,
and a critic that declares a match while notes remain is sent back once.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

from .llm import image_block
from .prompts import CRITIC, PLANNER, Critique, Plan


@dataclass
class AgentSettings:
    max_iterations: int = 3          # critic rounds after the first generation
    max_repairs: int = 2             # retries when the model's output does not validate
    render: bool = True              # render in Blender after approval (needs Blender)
    views: tuple = ("aerial", "top", "street")
    detail: str = "lowpoly"          # plant detail for the final render and export ("full" = high detail)


ORDER = ["planner", "generate", "critic"]


async def structured(llm, messages, schema, max_repairs):
    """Call the model; on unparseable or invalid output, show it the error and ask again."""
    msgs, last = list(messages), ""
    for attempt in range(max_repairs + 1):
        parsed, err = await asyncio.to_thread(llm, msgs, schema)
        if parsed is not None:
            return parsed, attempt
        last = err or "no output"
        msgs = msgs + [{"role": "user", "content": f"That output was not valid: {last}\nReturn a corrected {schema.__name__}."}]
    raise RuntimeError(f"model output failed validation {max_repairs + 1} times: {last}")


def _summary(entry: dict) -> str:
    m = entry["measurements"]
    lines = [f"river: {'yes, flowing ' + str(m['river_flow']) + ', ' + str(m['bridges']) + ' bridge(s)' if m['river'] else 'none'}; "
             f"main roads {m['main_roads']}; blocks {m['blocks']}; parks {m['parks']}; buildings {m['buildings']}"]
    for name, d in m["districts"].items():
        lines.append(f"- {name} district (bearing {d['bearing_deg']} deg): {d['junction_angles']} junction angles, "
                     f"{d['right_angle_share']} right-angle share, block scale {d['block_scale']}")
    return "\n".join(lines)


def make_nodes(llm, tools, settings: AgentSettings | None = None, ask_human=None) -> dict:
    settings = settings or AgentSettings()

    async def planner(state):
        msgs = [{"role": "system", "content": PLANNER},
                {"role": "user", "content": f"Description: {state['prompt']}\n\nReturn a Plan."}]
        plan, repairs = await structured(llm, msgs, Plan, settings.max_repairs)
        return {"spec": plan.spec.model_dump(mode="json"), "iteration": 0, "repairs": repairs,
                "notes": [f"planner: {plan.rationale}"], "history": []}

    async def generate(state):
        out = await tools.call("generate_city", {"spec": state["spec"]})
        if not out.get("ok"):
            raise RuntimeError(f"generate_city failed: {out.get('errors')}")
        entry = {"iteration": state.get("iteration", 0), "spec": state["spec"], "run_id": out["run_id"],
                 "plan_view": out["plan_view"], "notes": out["notes"], "measurements": out["measurements"],
                 "stats": {k: out["stats"].get(k) for k in ("buildings", "plants", "lots", "faces_in_scene")}}
        best = state.get("best")
        update = {"history": [entry]}
        if best is None or len(entry["notes"]) <= len(best["notes"]):
            update["best"] = entry
        return update

    async def critic(state):
        last, best = state["history"][-1], state["best"]
        it = state.get("iteration", 0)
        reverted = None
        if best is not last and len(last["notes"]) > len(best["notes"]):
            reverted = (f"The last revision made the fit worse ({len(last['notes'])} notes against "
                        f"{len(best['notes'])}); it was reverted to the best specification so far.")
        current = best
        if not current["notes"] and it > 0:
            return {"done": True, "stop_reason": "no differences from the specification", "spec": current["spec"]}
        if it >= settings.max_iterations:
            return {"done": True, "stop_reason": f"reached {settings.max_iterations} revisions", "spec": current["spec"]}
        text = (f"Description: {state['prompt']}\n\nCurrent specification:\n{json.dumps(current['spec'], indent=1)}\n\n"
                f"Measurements:\n{_summary(current)}\n\nNotes (measured differences):\n"
                + ("\n".join(f"- {n}" for n in current["notes"]) or "- none")
                + (f"\n\n{reverted}" if reverted else "") + "\n\nReturn a Critique.")
        msgs = [{"role": "system", "content": CRITIC},
                {"role": "user", "content": [{"type": "text", "text": text}, image_block(current["plan_view"])]}]
        crit, repairs = await structured(llm, msgs, Critique, settings.max_repairs)
        overrules = state.get("overrules", 0)
        if crit.matches_description and current["notes"] and overrules == 0:
            msgs += [{"role": "assistant", "content": crit.model_dump_json()},
                     {"role": "user", "content": "The notes still list measured differences. Revise the specification "
                                                 "to address them, or explain in the assessment why the description is met anyway."}]
            crit, more = await structured(llm, msgs, Critique, settings.max_repairs)
            repairs += more
            overrules = 1
        notes = [f"critic {it + 1}: {crit.assessment}"] + ([reverted] if reverted else [])
        update = {"notes": notes, "repairs": state.get("repairs", 0) + repairs, "overrules": overrules,
                  "reverts": state.get("reverts", 0) + bool(reverted)}
        new = crit.spec.model_dump(mode="json")
        if crit.matches_description or new == current["spec"]:
            return {**update, "done": True, "spec": current["spec"],
                    "stop_reason": "critic: the town fits the description"}
        return {**update, "done": False, "spec": new, "iteration": it + 1}

    async def approval(state):
        best = state["best"]
        if ask_human is None or not state.get("export_name"):
            return {"approved": False}
        answer = ask_human({"question": f"Render and export this town as '{state['export_name']}'?",
                            "plan_view": best["plan_view"], "notes": best["notes"], "stats": best["stats"],
                            "spec": best["spec"]})
        return {"approved": bool(answer)}

    async def exporter(state):
        best = state["best"]
        result = {}
        if settings.render:
            result["render"] = await tools.call("render_city", {"run_id": best["run_id"], "views": list(settings.views),
                                                                "detail": settings.detail})
        result["export"] = await tools.call("export_city", {"run_id": best["run_id"], "name": state["export_name"],
                                                            "detail": settings.detail})
        return {"export_result": result}

    return {"planner": planner, "generate": generate, "critic": critic, "approval": approval, "exporter": exporter}


def route_after_critic(state) -> str:
    return "approval" if state.get("done") else "generate"
