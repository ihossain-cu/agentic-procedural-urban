"""Building designs for each kind of lot, made with the buildings project's spec and validator.

    house        detached house, 1-3 storeys, pitched roof, set back behind a front garden
    rowhouse     narrow terraced house, 2-4 storeys, built to the street line
    commercial   shops below, flats or offices above, 3-6 storeys, built to the street line
    civic        a larger composite building (L, T, U, setback) on a big central lot
    mall         a strip mall or shopping plaza, set back behind a parking forecourt (retail land use)

style "classic" (the default) makes houses and rowhouses as plain single blocks, exactly as before.
style "typed" makes them with the buildings project's building-type samplers instead: houses with
porches, steps, bay windows and garage or side wings, and townhouse rows of 3-5 units with party walls
and stoops, so one design fills a whole stretch of terrace.

Designs come in a range of sizes; a lot takes the largest design that fits it, so identical designs
recur across the town and share meshes.
"""

from __future__ import annotations

import random

from pba.spec import LAYOUTS, PALETTES, BuildingSpec, _rand_details, sample_spec, validate_spec
from pba.typologies import sample_typology

KINDS = ("house", "rowhouse", "commercial", "civic", "mall")
STYLES = ("classic", "typed")
MAX_WIDTH = {"house": 16.0, "rowhouse": 30.0, "mall": 90.0}   # typed designs wider than this never fit their lots


def _span(s: BuildingSpec) -> float:
    xs = [v for m in s.masses for v in (m.x - m.width / 2, m.x + m.width / 2)]
    return max(xs) - min(xs)


def typed_design(rng: random.Random, kind: str) -> BuildingSpec:
    """A house, townhouse row or mall from the buildings project's samplers, narrow enough for its lots."""
    for _ in range(200):
        t = {"house": "house", "rowhouse": "townhouse_row"}.get(kind) or rng.choice(["strip_mall", "strip_mall", "plaza_mall"])
        s = sample_typology(rng, t)
        if _span(s) <= MAX_WIDTH[kind] and (kind != "rowhouse" or s.details[0].units <= 5):
            return s
    raise RuntimeError(f"could not make a typed {kind} design")


def _roof(rng, w, d, kind):
    if kind == "commercial" or (kind == "rowhouse" and rng.random() < 0.4):
        return {"type": "flat", "parapet_height": round(rng.uniform(0.4, 1.0), 2)}
    t = rng.choice(["gable", "gable", "hip"] + (["mansard"] if kind == "rowhouse" else []))
    h = round(rng.uniform(2.0, min(4.5, 0.45 * min(w, d))), 2)
    axis = "x" if kind == "rowhouse" else rng.choice(["x", "y"])     # terraces run their ridge along the street
    return {"type": t, "height": h, "ridge_axis": axis}


SIZES = {  # width (along the street), depth, storeys
    "house": ((8.0, 13.0), (8.0, 11.0), (1, 3)),
    "rowhouse": ((5.5, 9.0), (9.0, 13.0), (2, 4)),
    "commercial": ((10.0, 24.0), (11.0, 16.0), (3, 6)),
}


def design(rng: random.Random, kind: str, style: str = "classic") -> BuildingSpec:
    if kind == "mall" or (style == "typed" and kind == "house"):
        return typed_design(rng, kind)
    if style == "typed" and kind == "rowhouse":
        if rng.random() < 0.5:
            return typed_design(rng, kind)
        # a single narrow terraced house to fill the gaps between rows: party walls, a stoop
        s = design(rng, kind)
        d = s.details[0]
        extra = {"party_walls": True, "front_steps": rng.choice([0, 2, 3]) if d.has_door else 0}
        out, _ = validate_spec({**s.model_dump(), "building_type": "townhouse",
                                "details": [{**d.model_dump(), **extra}]})
        return out or s
    if kind == "civic":
        for _ in range(50):
            s = sample_spec(rng, rng.choice([k for k in LAYOUTS if k != "podium_tower"]))
            if max(m.num_floors for m in s.masses) <= 6:
                return s
        return s
    (w0, w1), (d0, d1), (f0, f1) = SIZES[kind]
    for _ in range(200):
        w, d = round(rng.uniform(w0, w1), 1), round(rng.uniform(d0, d1), 1)
        gfh = round(rng.uniform(3.6, 4.4), 2) if kind == "commercial" else round(rng.uniform(2.9, 3.3), 2)
        fh = round(rng.uniform(2.9, 3.4), 2)
        mass = dict(name="main", width=w, depth=d, num_floors=rng.randint(f0, f1), roof=_roof(rng, w, d, kind))
        det = _rand_details(rng, mass, gfh, fh, True)
        det["facade"]["storefront"] = kind == "commercial"
        if kind == "house":
            det["has_balconies"] = False
        data = dict(ground_floor_height=gfh, floor_height=fh, masses=[mass], details=[det],
                    palette={**rng.choice(PALETTES), "window": "#2e3b4e", "door": "#5a3825"})
        spec, _ = validate_spec(data)
        if spec is not None:
            return spec
    raise RuntimeError(f"could not make a {kind} design")


def catalog(rng: random.Random, counts: dict[str, int], style: str = "classic") -> dict[str, BuildingSpec]:
    """{"house_00": spec, ...} with `counts[kind]` designs of each kind."""
    if style not in STYLES:
        raise ValueError(f"unknown building style {style!r}: use one of {STYLES}")
    return {f"{kind}_{k:02d}": design(rng, kind, style) for kind, n in counts.items() for k in range(n)}
