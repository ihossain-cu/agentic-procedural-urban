"""Plan a town from a description.

    python -m urban.agent.cli --prompt "a riverside market town with a medieval core and a planned grid suburb to the south"
    python -m urban.agent.cli --prompt "..." --export-name market_town     # asks before rendering and exporting
    python -m urban.agent.cli --prompt "..." --no-render                   # export the .json only, no Blender render
    python -m urban.agent.cli --prompt "..." --export-name t --detail full # high-detail plants in the render and export

Needs OPENAI_API_KEY and URBAN_MODEL (a vision-capable model), e.g. in a .env file.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
import uuid
from pathlib import Path

from .graph import build_graph, run_session
from .llm import OpenAIStructuredLLM
from .nodes import AgentSettings
from .tools import McpTools


def load_dotenv(path: Path = Path(".env")) -> None:
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def ask_in_terminal(payload: dict) -> bool:
    print("\n=== Human approval required ===")
    print(payload["question"])
    print(f"  plan view: {payload['plan_view']}")
    print(f"  {payload['stats']}")
    for n in payload["notes"] or ["no differences from the specification"]:
        print(f"  - {n}")
    return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


async def main_async(args) -> None:
    load_dotenv()
    llm = OpenAIStructuredLLM()
    settings = AgentSettings(max_iterations=args.iterations, render=not args.no_render, detail=args.detail)
    t0 = time.time()
    async with McpTools.stdio(Path(args.workspace), engine=args.engine) as tools:
        graph = build_graph(llm, tools, settings)
        inputs = {"prompt": args.prompt, "export_name": args.export_name or ""}
        state = await run_session(graph, inputs, uuid.uuid4().hex, ask_in_terminal)
    print(f"\nModel {llm.model_name}, {time.time() - t0:.0f} s, stop: {state.get('stop_reason')}")
    for n in state.get("notes", []):
        print(f"  {n}")
    for h in state.get("history", []):
        print(f"  iteration {h['iteration']}: {len(h['notes'])} note(s), {h['stats']['buildings']} buildings, plan {h['plan_view']}")
    best = state["best"]
    print(f"\nBest: iteration {best['iteration']}, plan view {best['plan_view']}")
    for n in best["notes"]:
        print(f"  - {n}")
    if state.get("export_result"):
        print(f"Export: {state['export_result']}")


def main() -> None:
    p = argparse.ArgumentParser(description="Plan a town from a description")
    p.add_argument("--prompt", required=True)
    p.add_argument("--export-name")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--detail", choices=["lowpoly", "full"], default="lowpoly",
                   help="plant detail of the final render and export; planning always uses low-poly plants")
    p.add_argument("--engine", default="WORKBENCH")
    p.add_argument("--workspace", default="workspace")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
