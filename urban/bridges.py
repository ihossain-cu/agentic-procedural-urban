"""Bridges with form: where a street crosses the river, a structure under and beside its deck.

    plain   as before: the street surface carried across, nothing more
    beam    a concrete deck slab with parapets, standing on piers in the channel and on an abutment at
            each bank
    arch    a stone bridge: one or more segmental arches springing just above the water, spandrel walls
            up to the deck, stone parapets, piers between the arches and abutments at the banks

The street surface itself stays a ground polygon, as before; the bridge adds one raw mesh in world
coordinates (Town.terrain, source kind "bridges"). On terrain the junctions at either end of a beam or
arch bridge are graded up so the deck clears the water (DECK_ABOVE_WATER), and the approaches ramp up to
it. On flat ground the river has no channel, so a bridge gets its parapets only.

Plain Python. The LLM picks the style (CitySpec.river.bridges); every number is here.
"""

from __future__ import annotations

import math

from .geom2d import Point, cross, dist, segment_intersection, sub

STYLES = ("plain", "beam", "arch")
DECK_ABOVE_WATER = {"beam": 2.6, "arch": 3.4}   # street surface over the water at the crossing, on terrain (m)
BANK_REACH = 4.0        # the structure reaches this far beyond the water's edge, into each bank (m)
SLAB = 0.8              # deck slab depth under the street surface (m)
PARAPET = (0.4, 1.0)    # parapet width and height above the street surface (m)
PIER_EVERY = 14.0       # beam bridges: largest span between supports (m)
PIER = 1.2              # pier thickness along the street (m)
ARCH_SPAN = 22.0        # arch bridges: largest arch (m)
ARCH_PIER = 2.0         # pier between arches (m)
SPRING = 0.3            # arches spring this far above the water (m)
ARCH_RING = 0.6         # stone over the crown of an arch (m)
ARCH_SEGMENTS = 10
ABUTMENT = 2.0          # abutment length along the street (m)
COLORS = {"arch": "#a89e8c", "beam": "#b4b2ab", "parapet_arch": "#bdb4a3", "parapet_beam": "#c8c6bf"}


class _Mesh:
    def __init__(self):
        self.verts, self.faces, self.fm = [], [], []

    def face(self, pts, mat: int, out):
        """A planar face; reversed if needed so its normal points along `out` (x, y, z)."""
        n = _normal(pts)
        if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0:
            pts = pts[::-1]
        self.faces.append(list(range(len(self.verts), len(self.verts) + len(pts))))
        self.verts.extend([[round(c, 3) for c in p] for p in pts])
        self.fm.append(mat)

    def box(self, base: list[Point], zb: list[float], zt: list[float], mat: int):
        """A box on a 4-point base (any order around), bottom heights zb and top heights zt per corner."""
        cx = sum(p[0] for p in base) / 4
        cy = sum(p[1] for p in base) / 4
        bot = [(p[0], p[1], z) for p, z in zip(base, zb)]
        top = [(p[0], p[1], z) for p, z in zip(base, zt)]
        self.face(bot, mat, (0, 0, -1))
        self.face(top, mat, (0, 0, 1))
        for i in range(4):
            j = (i + 1) % 4
            mx, my = (base[i][0] + base[j][0]) / 2 - cx, (base[i][1] + base[j][1]) / 2 - cy
            self.face([bot[i], bot[j], top[j], top[i]], mat, (mx, my, 0))


def _normal(pts):
    """Newell's normal of a polygon."""
    nx = ny = nz = 0.0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return nx, ny, nz


def crossings(graph, river: list[Point]) -> list[tuple[int, int, Point, float]]:
    """Street edges that cross the river: (a, b, crossing point, sine of the crossing angle)."""
    out = []
    for (a, b) in sorted(graph.kind):
        p, q = graph.nodes[a], graph.nodes[b]
        for r0, r1 in zip(river, river[1:]):
            hit = segment_intersection(p, q, r0, r1)
            if hit:
                t = hit[0]
                c = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                d1, d2 = sub(q, p), sub(r1, r0)
                s = abs(cross(d1, d2)) / max(math.hypot(*d1) * math.hypot(*d2), 1e-9)
                out.append((a, b, c, max(s, 0.3)))
                break
    return out


def bridge_mesh(style: str, graph, river: list[Point], half: float, width_of, deck_z, water_z, bed_z,
                ground_z, flat: bool) -> tuple[dict | None, int]:
    """One raw mesh for every bridge in town, and the number of bridges.
    width_of(kind) is a carriageway's width; deck_z(a, b, p) the street surface height on edge a-b at p;
    water_z(p) and bed_z(p) the water surface and channel bed under p; ground_z(p) the ground."""
    if style == "plain":
        return None, 0
    m = _Mesh()
    mat_main, mat_par = 0, 1
    n = 0
    for a, b, c, sin in crossings(graph, river):
        n += 1
        p, q = graph.nodes[a], graph.nodes[b]
        L = dist(p, q)
        u = ((q[0] - p[0]) / L, (q[1] - p[1]) / L)
        v = (-u[1], u[0])
        sc = ((c[0] - p[0]) * u[0] + (c[1] - p[1]) * u[1])            # crossing, distance along the edge
        S = (half + BANK_REACH) / sin                                  # half the bridge's length
        s0, s1 = max(0.0, sc - S), min(L, sc + S)
        W = width_of(graph.kind[graph.key(a, b)]) / 2                  # half the carriageway
        pw, ph = PARAPET

        def at(s, off):
            return (p[0] + u[0] * s + v[0] * off, p[1] + u[1] * s + v[1] * off)

        def z(s):
            return deck_z(a, b, at(s, 0.0))

        # parapets, both sides, in pieces that follow the deck's slope
        k = max(1, int(math.ceil((s1 - s0) / 6.0)))
        for side in (1, -1):
            o0, o1 = side * W, side * (W + pw)
            for i in range(k):
                t0, t1 = s0 + (s1 - s0) * i / k, s0 + (s1 - s0) * (i + 1) / k
                base = [at(t0, o0), at(t1, o0), at(t1, o1), at(t0, o1)]
                zb = [z(t0) - (0 if flat else SLAB), z(t1) - (0 if flat else SLAB)]
                zt = [z(t0) + ph, z(t1) + ph]
                m.box(base, [zb[0], zb[1], zb[1], zb[0]], [zt[0], zt[1], zt[1], zt[0]], mat_par)
        if flat:
            continue
        wz, bz = water_z(c), bed_z(c)
        Wo = W + pw
        if style == "beam":
            # the slab, in pieces under the street surface (its top 2 cm under it)
            for i in range(k):
                t0, t1 = s0 + (s1 - s0) * i / k, s0 + (s1 - s0) * (i + 1) / k
                base = [at(t0, -W), at(t1, -W), at(t1, W), at(t0, W)]
                za, zb_ = z(t0), z(t1)
                m.box(base, [za - SLAB, zb_ - SLAB, zb_ - SLAB, za - SLAB], [za - 0.02, zb_ - 0.02, zb_ - 0.02, za - 0.02], mat_main)
            spans = max(1, int(math.ceil((s1 - s0) / PIER_EVERY)))
            for i in range(1, spans):
                t = s0 + (s1 - s0) * i / spans
                base = [at(t - PIER / 2, -W + 0.5), at(t + PIER / 2, -W + 0.5), at(t + PIER / 2, W - 0.5), at(t - PIER / 2, W - 0.5)]
                top = z(t) - SLAB
                m.box(base, [bz - 0.5] * 4, [top] * 4, mat_main)
        else:
            spans = max(1, int(math.ceil((s1 - s0 - 2 * ABUTMENT) / ARCH_SPAN)))
            inner0, inner1 = s0 + ABUTMENT, s1 - ABUTMENT
            span = (inner1 - inner0 - (spans - 1) * ARCH_PIER) / spans
            zs = wz + SPRING
            for i in range(spans):
                x0 = inner0 + i * (span + ARCH_PIER)
                x1 = x0 + span
                crown = min(z((x0 + x1) / 2) - ARCH_RING, zs + 0.5 * span)
                rise = max(crown - zs, 0.2)
                pts = _arch(x0, x1, zs, rise)
                for (sa, za), (sb, zb_) in zip(pts, pts[1:]):
                    # intrados (soffit), facing down
                    m.face([(*at(sa, -Wo), za), (*at(sb, -Wo), zb_), (*at(sb, Wo), zb_), (*at(sa, Wo), za)],
                           mat_main, (0, 0, -1))
                    for side in (1, -1):                          # spandrel walls, facing out
                        o = side * Wo
                        m.face([(*at(sa, o), za), (*at(sb, o), zb_), (*at(sb, o), z(sb) - 0.02), (*at(sa, o), z(sa) - 0.02)],
                               mat_main, (v[0] * side, v[1] * side, 0))
                if i < spans - 1:                                 # a pier between this arch and the next
                    base = [at(x1, -Wo), at(x1 + ARCH_PIER, -Wo), at(x1 + ARCH_PIER, Wo), at(x1, Wo)]
                    top = [z(x1) - 0.02, z(x1 + ARCH_PIER) - 0.02]
                    m.box(base, [bz - 0.5] * 4, [top[0], top[1], top[1], top[0]], mat_main)
            for t0, t1 in ((s0, inner0), (inner1, s1)):           # abutments into the banks
                base = [at(t0, -Wo), at(t1, -Wo), at(t1, Wo), at(t0, Wo)]
                g = min(ground_z(at((t0 + t1) / 2, 0.0)), zs) - 0.5
                m.box(base, [g] * 4, [z(t0) - 0.02, z(t1) - 0.02, z(t1) - 0.02, z(t0) - 0.02], mat_main)
        if style == "beam":
            for t0, t1 in ((s0, s0 + ABUTMENT / 2), (s1 - ABUTMENT / 2, s1)):
                base = [at(t0, -Wo), at(t1, -Wo), at(t1, Wo), at(t0, Wo)]
                g = min(ground_z(at((t0 + t1) / 2, 0.0)), wz) - 0.5
                m.box(base, [g] * 4, [z(t0) - SLAB, z(t1) - SLAB, z(t1) - SLAB, z(t0) - SLAB], mat_main)
    if not m.faces:
        return None, n
    xs, ys, zs_ = zip(*m.verts)
    role = "wall" if style == "arch" else "concrete"
    return {"verts": m.verts, "faces": m.faces, "face_materials": m.fm,
            "materials": [{"role": role, "color": COLORS[style]},
                          {"role": "coping" if style == "arch" else "concrete", "color": COLORS[f"parapet_{style}"]}],
            "bbox": [min(xs), max(xs), min(ys), max(ys), min(zs_), max(zs_)],
            "radius": max(abs(min(xs)), abs(max(xs)), abs(min(ys)), abs(max(ys))),
            "source": {"generator": "urban", "kind": "bridges", "style": style}}, n


def _arch(x0: float, x1: float, zs: float, rise: float) -> list[tuple[float, float]]:
    """A segmental (circular) arch from x0 to x1 springing at zs with the given rise: (s, z) points."""
    half = (x1 - x0) / 2
    R = (half ** 2 + rise ** 2) / (2 * rise)
    cz = zs + rise - R
    xm = (x0 + x1) / 2
    out = []
    for i in range(ARCH_SEGMENTS + 1):
        s = x0 + (x1 - x0) * i / ARCH_SEGMENTS
        out.append((s, cz + math.sqrt(max(R * R - (s - xm) ** 2, 0.0))))
    return out
