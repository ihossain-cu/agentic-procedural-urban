"""A short camera flight over a generated town, for a fly-through video.

The flight comes in from beyond the town edge, high up, glides down to cruise over a main road into the
centre, then circles the centre while looking at it. Everything here is plain geometry on the town that
make_generated_town returns: the street graph gives the route, the heightfield (if any) the ground, and the
placed bounding boxes of the buildings and plants a clearance map, so the camera never passes through a
roof or a tree crown. Blender only plays the frames back (blender/build_scene.py, view "flythrough").

    path = flight_path(town, plan, seconds=12, fps=24)
    town.cameras["flythrough"] = path            # {"fps", "lens", "frames": [{"location", "target"}, ...]}

The same town gives the same flight: there is no randomness in it.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .geom2d import dist

CELL = 4.0                 # clearance map cell (m)
CLEAR_RADIUS = 18.0        # look this far round the camera for the tallest object (m)
CLEARANCE = 10.0           # metres above the tallest object nearby
CRUISE = 26.0              # cruise height above the ground over the road (m)
LOOK_AHEAD = 80.0          # the camera looks at the route this far ahead (m)


def _route(plan) -> list[tuple[float, float]]:
    """The street route from a main road near the town edge to the junction nearest the centre, preferring
    main roads (Dijkstra; ties broken by node index, so the result is deterministic)."""
    g = plan.graph
    R = plan.settings.radius
    centre = plan.centre
    nodes = sorted({v for e in g.kind for v in e})
    if not nodes:
        raise ValueError("the town has no streets to fly along")
    main = sorted({v for e, k in g.kind.items() if k == "main" for v in e}) or nodes
    start = min(main, key=lambda v: (abs(dist(g.nodes[v], centre) - 0.85 * R), v))
    goal = min(nodes, key=lambda v: (dist(g.nodes[v], centre), v))
    best = {start: 0.0}
    prev: dict[int, int] = {}
    heap = [(0.0, start)]
    while heap:
        d, v = heapq.heappop(heap)
        if v == goal:
            break
        if d > best.get(v, math.inf):
            continue
        for w in sorted(g.adj[v]):
            k = g.kind.get(g.key(v, w), "local")
            nd = d + dist(g.nodes[v], g.nodes[w]) * (1.0 if k == "main" else 2.0)
            if nd < best.get(w, math.inf):
                best[w] = nd
                prev[w] = v
                heapq.heappush(heap, (nd, w))
    path = [goal]
    while path[-1] != start:
        if path[-1] not in prev:          # not connected: fly straight in from the start
            path = [goal, start]
            break
        path.append(prev[path[-1]])
    return [g.nodes[v] for v in reversed(path)]


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, i]) for i in range(pts.shape[1])], axis=1)


def _smooth(a: np.ndarray, window: int) -> np.ndarray:
    """Moving average with the ends held (edge padding)."""
    if window < 2 or len(a) < 3:
        return a.copy()
    k = np.ones(window) / window
    pad = window // 2
    ap = np.pad(a, [(pad, window - 1 - pad)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    if a.ndim == 1:
        return np.convolve(ap, k, mode="valid")
    return np.stack([np.convolve(ap[:, i], k, mode="valid") for i in range(a.shape[1])], axis=1)


def clearance_map(town, cell: float = CELL):
    """Tallest object top (m) over each cell of the town extent, from the instances' placed bounding boxes.
    Returns (x0, y0, cell, tops)."""
    x0, x1, y0, y1 = town.extent
    nx, ny = int(math.ceil((x1 - x0) / cell)) + 1, int(math.ceil((y1 - y0) / cell)) + 1
    tops = np.full((ny, nx), -math.inf)
    for key, pl in town.instances:
        m = town.meshes[key]
        bx0, bx1, by0, by1, _, bz1 = m.get("bbox") or _bbox(m)
        sc = pl.get("scale", 1.0)
        a = math.radians(pl.get("rotation_deg", 0.0))
        ca, sa = math.cos(a), math.sin(a)
        px, py = pl.get("x", 0.0), pl.get("y", 0.0)
        xs = [px + sc * (ca * x - sa * y) for x in (bx0, bx1) for y in (by0, by1)]
        ys = [py + sc * (sa * x + ca * y) for x in (bx0, bx1) for y in (by0, by1)]
        i0, i1 = max(0, int((min(xs) - x0) // cell)), min(nx - 1, int((max(xs) - x0) // cell))
        j0, j1 = max(0, int((min(ys) - y0) // cell)), min(ny - 1, int((max(ys) - y0) // cell))
        if i0 > i1 or j0 > j1:
            continue
        top = pl.get("z", 0.0) + sc * bz1
        tops[j0:j1 + 1, i0:i1 + 1] = np.maximum(tops[j0:j1 + 1, i0:i1 + 1], top)
    return x0, y0, cell, tops


def _bbox(m):
    xs, ys, zs = zip(*m["verts"])
    return [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)]


def _max_near(cmap, pts: np.ndarray, radius: float) -> np.ndarray:
    """Tallest object top within radius of each plan point (-inf where there is none)."""
    from scipy.ndimage import maximum_filter

    x0, y0, cell, tops = cmap
    r = int(math.ceil(radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    near = maximum_filter(tops, footprint=(xx ** 2 + yy ** 2) <= r * r, mode="constant", cval=-math.inf)
    i = np.clip(((pts[:, 0] - x0) // cell).astype(int), 0, tops.shape[1] - 1)
    j = np.clip(((pts[:, 1] - y0) // cell).astype(int), 0, tops.shape[0] - 1)
    return near[j, i]


def flight_path(town, plan, seconds: float = 12.0, fps: int = 24, lens: float = 28.0) -> dict:
    """Camera location and target for every frame of the flight (see the module notes)."""
    if not 2.0 <= seconds <= 120.0:
        raise ValueError(f"seconds must be from 2 to 120, got {seconds}")
    if not 1 <= fps <= 120:
        raise ValueError(f"fps must be from 1 to 120, got {fps}")
    R = plan.settings.radius
    c = np.asarray(plan.centre, float)
    hf = town.heightfield
    ground = (lambda p: np.array([hf(x, y) for x, y in p])) if hf is not None else (lambda p: np.zeros(len(p)))

    route = np.asarray(_route(plan), float)
    out = route[0] - c
    out = out / (np.linalg.norm(out) or 1.0)
    approach = route[0] + out * 0.45 * R                         # beyond the edge, on the road's line
    glide = np.vstack([approach, route])
    ro = 0.22 * R                                                 # orbit radius round the centre
    d_c = np.linalg.norm(_resample(glide, 2.0) - c, axis=1)
    glide = _resample(glide, 2.0)
    stop = int(np.argmax(d_c <= ro)) if (d_c <= ro).any() else len(glide) - 1
    glide = glide[:max(stop, 2)]
    a0 = math.atan2(*(glide[-1] - c)[::-1])
    hd, tc = glide[-1] - glide[-2], c - glide[-1]
    turn = -1.0 if hd[0] * tc[1] - hd[1] * tc[0] > 0 else 1.0     # circle the way the road was bending
    sweep = math.radians(160.0)
    n_orbit = max(8, int(ro * sweep / 2.0))
    ang = a0 + turn * np.linspace(0.0, sweep, n_orbit)
    orbit = c + ro * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    rg = np.linalg.norm(glide[-1] - orbit[0])
    plan_pts = np.vstack([glide, orbit[1:] if rg < 1e-6 else orbit])
    n_glide = len(glide)
    plan_pts = _smooth(plan_pts, 25)                              # rounds the corners (about 50 m)

    # heights: high at the start, down to cruise over the road, up a little for the orbit; always clear
    cmap = clearance_map(town)
    zg = ground(plan_pts)
    near = _max_near(cmap, plan_pts, CLEAR_RADIUS)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(plan_pts, axis=0), axis=1))])
    sg = s[min(n_glide, len(s) - 1)]
    descend = np.clip(s / max(0.4 * sg, 1.0), 0.0, 1.0)
    descend = descend * descend * (3 - 2 * descend)
    rise = np.clip((s - sg) / max(s[-1] - sg, 1.0), 0.0, 1.0)
    above = (0.32 * R) * (1 - descend) + CRUISE * descend + 14.0 * rise
    z = np.maximum(zg + above, near + CLEARANCE)
    z = np.maximum(_smooth(z, 31), near + CLEARANCE)

    # targets: the route ahead (looking a little down), then the centre during the orbit
    tgt = np.empty((len(plan_pts), 3))
    zc = float(ground(c[None])[0]) + 6.0
    for k in range(len(plan_pts)):
        if k < n_glide:                                           # high up, look further ahead (about 20 deg down)
            reach = max(LOOK_AHEAD, 2.7 * (z[k] - zg[k]))
            j = min(int(np.searchsorted(s, s[k] + reach)), len(plan_pts) - 1)
            ahead = plan_pts[j] if j < n_glide else c
            gz = float(ground(ahead[None])[0])
            tgt[k] = [ahead[0], ahead[1], gz + 0.3 * (z[k] - gz)]
        else:
            tgt[k] = [c[0], c[1], zc]
    tgt = _smooth(tgt, 41)

    # frames along the arc length, easing in and out
    n = int(round(seconds * fps))
    t = np.linspace(0.0, 1.0, n)
    u = t - np.sin(2 * math.pi * t) / (2 * math.pi) * 0.35       # slower at the ends
    sf = u * s[-1]
    loc = np.stack([np.interp(sf, s, plan_pts[:, 0]), np.interp(sf, s, plan_pts[:, 1]), np.interp(sf, s, z)], axis=1)
    tar = np.stack([np.interp(sf, s, tgt[:, i]) for i in range(3)], axis=1)
    near_f = _max_near(cmap, loc[:, :2], CLEAR_RADIUS)
    loc[:, 2] = np.maximum(loc[:, 2], near_f + CLEARANCE)
    frames = [{"location": [round(float(v), 2) for v in p], "target": [round(float(v), 2) for v in q]}
              for p, q in zip(loc, tar)]
    return {"fps": int(fps), "lens": float(lens), "frames": frames,
            "length_m": round(float(s[-1]), 1), "seconds": round(n / fps, 2)}


def check_flight(f: dict) -> None:
    """Plain-language checks for a "flythrough" camera in a scene (urban.scene.scene_payload)."""
    if not isinstance(f, dict) or not isinstance(f.get("frames"), list):
        raise ValueError('cameras "flythrough" needs "frames": a list of {"location": [x, y, z], "target": [x, y, z]}')
    fps = f.get("fps", 24)
    if not (isinstance(fps, int) and 1 <= fps <= 120):
        raise ValueError(f'cameras "flythrough": fps must be a whole number from 1 to 120, got {fps!r}')
    if len(f["frames"]) < 2:
        raise ValueError('cameras "flythrough": at least 2 frames are needed')
    for n, fr in enumerate(f["frames"]):
        for k in ("location", "target"):
            v = fr.get(k) if isinstance(fr, dict) else None
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in v)):
                raise ValueError(f'cameras "flythrough" frame {n}: {k} must be three numbers [x, y, z]')
        if fr["location"] == fr["target"]:
            raise ValueError(f'cameras "flythrough" frame {n}: the camera looks at its own location')
