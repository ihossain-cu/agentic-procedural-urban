"""A generated district: streets grown like a real town, and the blocks between them.

    python -m urban.district --plan district.png             # one town, plan view
    python -m urban.district --seeds 0 1 2 3 --plan docs/     # several towns
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .blocks import block_stats, find_blocks
from .streets import WIDTH, StreetSettings, grow_streets

COLORS = {"country": "#a8b98a", "street": "#55575a", "main": "#4a4c50", "sidewalk": "#b8b2a6",
          "land": "#d8cfbd", "plaza": "#c9bfa8", "water": "#6f9fc4", "edge": "#7d8a66",
          "bank": "#9db57f"}


def plan_view(plan, blocks, path, size: int = 1200, regularity: bool = False):
    from PIL import Image, ImageDraw

    xs, ys = zip(*plan.boundary)
    pad = 40
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    s = size / max(x1 - x0, y1 - y0)
    P = lambda p: ((p[0] - x0) * s, size - (p[1] - y0) * s)
    img = Image.new("RGB", (size, size), COLORS["country"])
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([P(p) for p in plan.boundary], outline=COLORS["edge"], width=2)
    if plan.river_polygon:
        d.polygon([P(p) for p in plan.river_polygon], fill=COLORS["water"])
    for a, b, k in plan.graph.edges():
        w = max(1, round(WIDTH[k] * s))
        d.line([P(a), P(b)], fill=COLORS["main" if k == "main" else "street"], width=w)
        r = w / 2
        for p in (a, b):
            cx, cy = P(p)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS["main" if k == "main" else "street"])
    for b in blocks:
        if b.sidewalk:
            d.polygon([P(p) for p in b.sidewalk], fill=COLORS["sidewalk"])
        if b.land:
            fill = COLORS["land"]
            if regularity:
                r = plan.regularity_at(b.centre)
                fill = (int(230 - 120 * r), int(200 - 40 * r), int(150 + 90 * r))
            d.polygon([P(p) for p in b.land], fill=fill, outline="#9c9280")
        elif b.kind == "plaza" and b.sidewalk:
            d.polygon([P(p) for p in b.sidewalk], fill=COLORS["plaza"])
        elif b.kind == "riverside" and b.sidewalk:
            d.polygon([P(p) for p in b.sidewalk], fill=COLORS["bank"])
    if plan.river_polygon:                                   # the river over its banks
        d.polygon([P(p) for p in plan.river_polygon], fill=COLORS["water"])
        for a, b, k in plan.graph.edges():                   # bridges over the river
            d.line([P(a), P(b)], fill=COLORS["main" if k == "main" else "street"], width=max(1, round(WIDTH[k] * s)))
    cx, cy = P(plan.centre)
    d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline="#b03030", width=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a district street network and its blocks")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--radius", type=float, default=420.0)
    p.add_argument("--no-river", action="store_true")
    p.add_argument("--plan", help="plan view: a .png file, or a folder for several seeds")
    p.add_argument("--regularity", action="store_true", help="tint blocks by district regularity")
    args = p.parse_args()
    for seed in args.seeds:
        t0 = time.time()
        plan = grow_streets(StreetSettings(seed=seed, radius=args.radius, river=not args.no_river))
        blocks = find_blocks(plan)
        dt = time.time() - t0
        print(f"seed {seed}: {plan.stats} | {block_stats(blocks)} | {dt:.1f} s")
        if args.plan:
            out = Path(args.plan)
            if out.suffix != ".png":
                out = out / f"district_{seed}.png"
            print(f"   plan view: {plan_view(plan, blocks, out, regularity=args.regularity)}")


if __name__ == "__main__":
    main()
