"""MCP server exposing the town generator.

    python -m urban.mcp_server        (stdio; environment: URBAN_WORKSPACE, URBAN_ENGINE)

Tools
-----
get_city_schema   read-only    JSON schema of a city specification
validate_city     read-only    check a specification; errors are written for an LLM to fix
generate_city     sandboxed    generate the town: plan view, statistics, measurements, and notes on how it
                               differs from the specification; files go to <workspace>/runs/<run_id>/
render_city       sandboxed    render a generated town in Blender (aerial, top, street views)
export_city       destructive  save a generated town as <workspace>/exports/<name>.blend and .json
                               (agents ask a human first)

Expected failures come back as {"ok": false, "errors": [...]}.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .generate import make_generated_town, with_plant_detail
from .measure import compare_to_spec, measure_town
from .scene import VIEWS, BlenderError, render_scene
from .spec import CitySpec, to_town_spec, validate_city
from .town import plan_view

SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def create_server(workspace: Path, plants: dict | None = None, engine: str = "WORKBENCH") -> MCPServer:
    """`plants` replaces the plant generator's meshes (tests use stand-ins)."""
    workspace = Path(workspace).resolve()
    towns: dict[str, dict] = {}
    server = MCPServer(
        "procedural-urban",
        instructions=(
            "Procedural town generator. Describe a town with a city specification (get_city_schema), generate it "
            "with generate_city, and read the returned measurements and notes, which say where the town differs "
            "from the specification. The plan view image shows the layout, north up. Render in Blender with "
            "render_city; export only with a human's approval."
        ),
    )

    def bad(msg: str) -> dict:
        return {"ok": False, "errors": [msg]}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_city_schema() -> dict:
        """JSON schema of a city specification: fields, ranges, defaults and descriptions."""
        return CitySpec.model_json_schema()

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def validate_city(spec: dict) -> dict:
        """Check a city specification without generating it."""
        parsed, errors = _validate(spec)
        return {"ok": True, "spec": parsed.model_dump(mode="json")} if parsed else {"ok": False, "errors": errors}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def generate_city(spec: dict, plan_size: int = 1200) -> dict:
        """Generate a town from a specification. Returns the run id, the plan view path, statistics,
        measurements per district, and notes on where the town differs from the specification."""
        parsed, errors = _validate(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        if not 300 <= plan_size <= 3000:
            return bad("plan_size must be between 300 and 3000")
        town, parts = make_generated_town(to_town_spec(parsed), plants=plants)
        run_id = f"city_{uuid.uuid4().hex[:8]}"
        out = workspace / "runs" / run_id
        out.mkdir(parents=True, exist_ok=True)
        plan = plan_view(town, out / "plan.png", size=plan_size)
        m = measure_town(town, parts)
        (out / "spec.json").write_text(json.dumps(parsed.model_dump(mode="json"), indent=1))
        towns[run_id] = {"town": town, "spec": parsed}
        return {"ok": True, "run_id": run_id, "plan_view": str(plan), "stats": town.stats, "measurements": m,
                "notes": compare_to_spec(parsed, m)}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def render_city(run_id: str, views: list[str] = ("aerial", "top", "street"), resolution: int = 1600,
                    detail: str = "lowpoly") -> dict:
        """Render a town made by generate_city in Blender. Views: aerial, top, street (eye level).
        detail "full" rebuilds the plants in high detail (about 8x the faces) for the render."""
        if run_id not in towns:
            return bad(f"unknown run_id {run_id!r}; generate the town first")
        if any(v not in VIEWS for v in views):
            return bad(f"views must be among {list(VIEWS)}")
        if not 256 <= resolution <= 4096:
            return bad("resolution must be between 256 and 4096")
        try:
            town = _detailed(run_id, detail)
            res = render_scene(town.scene(), workspace, views=tuple(views), resolution=resolution,
                               engine=engine, run_id=f"{run_id}_render_{detail}")
        except ValueError as exc:
            return bad(str(exc))
        except BlenderError as exc:
            return bad(str(exc))
        return {"ok": True, "renders": res.renders, "stats": res.stats}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True))
    def export_city(run_id: str, name: str, detail: str = "lowpoly") -> dict:
        """Save a generated town as <workspace>/exports/<name>.blend plus its scene and specification as JSON,
        overwriting files of that name. detail "full" exports high-detail plants. Callers should get human
        approval first."""
        if not SAFE_NAME.match(name):
            return bad("name may contain only letters, digits, '_' and '-' (max 64)")
        if run_id not in towns:
            return bad(f"unknown run_id {run_id!r}; generate the town first")
        exports = workspace / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        try:
            town = _detailed(run_id, detail)
        except ValueError as exc:
            return bad(str(exc))
        (exports / f"{name}.json").write_text(json.dumps({"spec": towns[run_id]["spec"].model_dump(mode="json"),
                                                          "scene": town.scene()}))
        try:
            render_scene(town.scene(), workspace, views=("top",), resolution=256, engine=engine,
                         run_id=f"{run_id}_export", save_blend=exports / f"{name}.blend")
        except BlenderError as exc:
            return {"ok": False, "errors": [str(exc)], "json": str(exports / f"{name}.json")}
        return {"ok": True, "blend": str(exports / f"{name}.blend"), "json": str(exports / f"{name}.json")}

    def _detailed(run_id: str, detail: str):
        if detail not in ("lowpoly", "full"):
            raise ValueError('detail must be "lowpoly" or "full"')
        town = towns[run_id]["town"]
        if detail == "lowpoly":
            return town
        key = f"town_{detail}"
        if key not in towns[run_id]:
            towns[run_id][key] = with_plant_detail(town, detail)
        return towns[run_id][key]

    return server


def _validate(spec: dict):
    return validate_city(spec) if isinstance(spec, dict) else (None, ["spec must be an object"])


def main() -> None:
    create_server(Path(os.environ.get("URBAN_WORKSPACE", "workspace")),
                  engine=os.environ.get("URBAN_ENGINE", "WORKBENCH")).run("stdio")


if __name__ == "__main__":
    main()
