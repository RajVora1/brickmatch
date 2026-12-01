"""Draw LEGO builds as clean pictures with no pieces poking through each other.

matplotlib's 3D mode sorts whole faces by their average depth, which goes wrong when faces of different sizes
are close together (that's why pieces looked like they were inside each other). This renderer avoids that by
cutting every piece into unit cells (one stud square by one plate high) and painting the cells from the back to
the front (the "painter's algorithm"). On a grid of equal cells that order is always correct: a cell can only
hide a cell that is further away, and every cell further away is painted first.

Slopes are cut the same way: the downhill row of a slope is split into plate-high slices, and each slice is
trimmed by the sloped surface.

Coordinates: x and y in studs, height in plates (like the layout format); a plate is drawn 0.4 studs tall.
The camera looks from the front right and above, so you see each piece's top, front (low y) and right side (high x).
"""
import math

from brickmatch.instructions import INVERTED, SLOPE_FACING, SLOPES, _rgb, bottom_cells, footprint, stud_cells

PLATE = 0.4  # plate height in studs
STUD_R, STUD_H = 0.3, 0.17
THETA, PHI = math.radians(32), math.radians(30)  # camera turn and tilt
CAM = (math.sin(THETA) * math.cos(PHI), -math.cos(THETA) * math.cos(PHI), math.sin(PHI))  # toward the camera
LIGHT = (0.15, -0.6, 0.78)
EDGE = (0.12, 0.12, 0.12)
MISSING_EDGE = (0.85, 0.05, 0.05)


def project(x, y, z):
    """3D point (studs, studs, studs) -> 2D picture point."""
    sx = x * math.cos(THETA) + y * math.sin(THETA)
    depth = x * math.sin(THETA) - y * math.cos(THETA)
    return sx, z * math.cos(PHI) - depth * math.sin(PHI)


def _dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def _shade(rgb, normal):
    n = math.sqrt(_dot(normal, normal))
    lit = max(0.0, _dot(normal, LIGHT) / (n * math.sqrt(_dot(LIGHT, LIGHT))))
    k = 0.5 + 0.5 * lit
    return tuple(min(1.0, c * k) for c in rgb)


def _clip(poly, f):
    """Keep the part of a convex polygon where f(point) >= 0 (Sutherland-Hodgman)."""
    out = []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        fa, fb = f(a), f(b)
        if fa >= -1e-9:
            out.append(a)
        if (fa >= -1e-9) != (fb >= -1e-9):
            t = fa / (fa - fb)
            out.append(tuple(pa + t * (pb - pa) for pa, pb in zip(a, b)))
    return out


def _area2d(pts):
    p = [project(*q) for q in pts]
    return abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))) / 2


BOX_FACES = {  # normal -> corners of that face of the unit box [0,1]^3 (z scaled later)
    (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
    (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
    (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    (1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
}


def _cells_of(p):
    """Yield (cell, kind) for every unit cell of a piece. kind is 'full', or ('cut', keep, normal, surface) for a
    cell that a flat cut passes through: keep(point) >= 0 inside the piece, normal points out of the cut, and
    surface(x, y) is the cut's height there (in studs).
    """
    w, d, h = footprint(p)
    studs = stud_cells(p)
    cut = _cut(p)
    for i in range(w):
        for j in range(d):
            cx, cy = p["x"] + i, p["y"] + j
            for k in range(h):
                cell = (cx, cy, p["z"] + k)
                if cut and cut[0](cx, cy, k, studs):
                    yield cell, ("cut", *cut[1:])
                else:
                    yield cell, "full"


def _downhill(p, x, y, row_x, row_y):
    """How far (0 to 1) a point is across the 1-stud row at (row_x, row_y), measured in the piece's facing
    direction: 0 at the row's uphill (back) edge, 1 at its downhill (front) edge."""
    fx, fy = SLOPE_FACING[p.get("rot", 0)]
    if fx > 0:
        return x - row_x
    if fx < 0:
        return row_x + 1 - x
    if fy > 0:
        return y - row_y
    return row_y + 1 - y


def _cut(p):
    """For pieces that are not plain boxes: (which cells are cut, keep, normal, surface), else None."""
    z0 = p["z"] * PLATE
    fx, fy = SLOPE_FACING[p.get("rot", 0)]
    w, d, _ = footprint(p)
    if p["piece"] in SLOPES:
        # The downhill row: its top falls from 3 plates at the back edge to 1 plate at the front edge.
        row_x = p["x"] + w - 1 if fx > 0 else p["x"]
        row_y = p["y"] + d - 1 if fy > 0 else p["y"]

        def surface(x, y):
            return z0 + (3 - 2 * _downhill(p, x, y, row_x, row_y)) * PLATE
        return ((lambda cx, cy, k, studs: (cx, cy) not in studs and k > 0),
                lambda q: surface(q[0], q[1]) - q[2], (fx * 2 * PLATE, fy * 2 * PLATE, 1.0), surface)
    if p["piece"] in INVERTED:
        # The overhang row: its underside rises from the bottom at the back edge to 2 plates up at the front edge.
        row_x = p["x"] + w - 1 if fx > 0 else p["x"]
        row_y = p["y"] + d - 1 if fy > 0 else p["y"]

        def surface(x, y):
            return z0 + 2 * _downhill(p, x, y, row_x, row_y) * PLATE
        under = bottom_cells(p)
        return ((lambda cx, cy, k, studs: (cx, cy) not in under and k < 2),
                lambda q: q[2] - surface(q[0], q[1]), (fx * 2 * PLATE, fy * 2 * PLATE, -1.0), surface)
    if p["piece"] == "arch_1x4":
        # A pointed opening under the middle two studs, 2 plates high in the middle.
        along_x = w > d
        a0 = p["x"] if along_x else p["y"]
        under = bottom_cells(p)

        def surface(x, y):
            t = (x if along_x else y) - a0  # 0 to 4 along the arch
            return z0 + max(0.0, 2 - 2 * abs(t - 2)) * PLATE

        def keep(q):
            return q[2] - surface(q[0], q[1])
        # Each middle cell is cut by a different flat side of the point, so pick the normal per cell side.
        return ((lambda cx, cy, k, studs: (cx, cy) not in under and k < 2), keep, None, surface)
    return None


def render(ax, pieces, missing=frozenset(), studs=True, edge_width=1.0):
    """Draw pieces on a 2D matplotlib axis. `missing` holds id()s of pieces to draw see-through with red edges.

    Returns the 2D bounding box (xmin, xmax, ymin, ymax) of what was drawn.
    """
    from matplotlib.collections import PolyCollection  # noqa: PLC0415

    owner, full = {}, set()
    for p in pieces:
        for cell, kind in _cells_of(p):
            owner[cell] = (p, kind)
            if kind == "full":
                full.add(cell)

    items = []  # (paint order key, polygons...) appended in order later

    def emit(key, poly2d, fill, edge, lw):
        items.append((key, len(items), poly2d, fill, edge, lw))

    # Collect visible faces per cell, then work out which edges are piece outlines.
    faces = []  # (key, piece, plane, pts3d, rgb, alpha)
    for cell, (p, kind) in owner.items():
        cx, cy, cz = cell
        rgb = _rgb(p)
        alpha = 0.35 if id(p) in missing else 1.0
        key = cx - cy + cz
        for normal, corners in BOX_FACES.items():
            if _dot(normal, CAM) <= 1e-9:
                continue  # facing away from the camera
            nb = (cx + normal[0], cy + normal[1], cz + normal[2])
            if nb in full:
                continue  # pressed against a solid cell: hidden
            if kind != "full" and normal == (0, 0, 1):
                continue  # inside a slope: the slice above (or nothing, at the top) covers it
            pts = [(cx + a, cy + b, (cz + c) * PLATE) for a, b, c in corners]
            if kind != "full":
                pts = _clip(pts, kind[1])
                if len(pts) < 3 or _area2d(pts) < 1e-6:
                    continue
            elif normal == (0, 0, 1) and nb in owner and owner[nb][0] is p:
                continue  # top of a slope's bottom slice, covered by the slice above
            frame_parts, glass = _split_glass(p, normal, pts)
            for part in frame_parts:
                faces.append((key, p, normal, part, _shade(rgb, normal), alpha))
            for part in glass:
                faces.append((key, p, normal, part, _shade(PANE_RGB, normal), alpha))
        if kind != "full":
            _, keep, n, surface = kind
            if n is None:  # arch: the side of the point this cell is on
                gx = surface(cx + 1, cy) - surface(cx, cy)
                gy = surface(cx, cy + 1) - surface(cx, cy)
                n = (gx, gy, -1.0)
            if _dot(n, CAM) > 1e-9:
                # The cut surface over this cell, trimmed to the cell's height band.
                cap = [(cx + a, cy + b, surface(cx + a, cy + b)) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]]
                cap = _clip(cap, lambda q: (cz + 1) * PLATE - q[2])
                cap = _clip(cap, lambda q: q[2] - cz * PLATE) if cap else cap
                if len(cap) >= 3 and _area2d(cap) > 1e-6:
                    faces.append((key, p, n, cap, _shade(rgb, n), alpha))

    # An edge shared by two faces of the same piece lying in the same plane is inside a surface: don't outline it.
    def ekey(a, b):
        ra, rb = tuple(round(v, 4) for v in a), tuple(round(v, 4) for v in b)
        return (ra, rb) if ra < rb else (rb, ra)

    def plane(normal, pts):
        n = math.sqrt(_dot(normal, normal))
        nn = tuple(round(v / n, 4) for v in normal)
        return nn, round(_dot(nn, pts[0]), 4)

    count = {}
    for _, p, normal, pts, *_ in faces:
        pl = plane(normal, pts)
        for i in range(len(pts)):
            k = (id(p), pl, ekey(pts[i], pts[(i + 1) % len(pts)]))
            count[k] = count.get(k, 0) + 1

    for key, p, normal, pts, rgb, alpha in faces:
        edge = MISSING_EDGE if id(p) in missing else EDGE
        poly = [project(*q) for q in pts]
        emit(key, poly, (*rgb, alpha), (*rgb, alpha), 1.0 if alpha == 1.0 else 0.0)  # fill, edged in its own color to hide seams
        pl = plane(normal, pts)
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            if count[(id(p), pl, ekey(a, b))] == 1 and math.dist(project(*a), project(*b)) > 1e-3:
                emit(key, [project(*a), project(*b)], "none", edge, 0.9 * edge_width)

    if studs:
        for p in pieces:
            rgb = _rgb(p)
            alpha = 0.35 if id(p) in missing else 1.0
            edge = MISSING_EDGE if id(p) in missing else EDGE
            top = p["z"] + footprint(p)[2]
            for sx, sy in stud_cells(p):
                if (sx, sy, top) in owner:
                    continue
                key = sx - sy + top  # painted with the (empty) cell the stud pokes into
                base = [(sx + 0.5 + STUD_R * math.cos(t), sy + 0.5 + STUD_R * math.sin(t))
                        for t in (2 * math.pi * k / 20 for k in range(20))]
                lower = [project(x, y, top * PLATE) for x, y in base]
                upper = [project(x, y, top * PLATE + STUD_H) for x, y in base]
                emit(key, _hull(lower + upper), (*_shade(rgb, (0.6, -0.8, 0)), alpha), edge, 0.6 * edge_width)
                emit(key, upper, (*_shade(rgb, (0, 0, 1)), alpha), edge, 0.6 * edge_width)

    items.sort(key=lambda t: (t[0], t[1]))
    ax.add_collection(PolyCollection([t[2] for t in items], facecolors=[t[3] for t in items],
                                     edgecolors=[t[4] for t in items], linewidths=[t[5] for t in items],
                                     closed=True, joinstyle="round", capstyle="round"))
    xs = [x for t in items for x, _ in t[2]]
    ys = [y for t in items for _, y in t[2]]
    return min(xs), max(xs), min(ys), max(ys)


PANE_RGB = (0.72, 0.86, 0.96)


def _pane_normals(p):
    w, d, _ = footprint(p)
    return [(0, -1, 0), (0, 1, 0)] if w > d else [(-1, 0, 0), (1, 0, 0)]


def _pane_sides(p):
    """The glass rectangle of a window as four f(point) >= 0 tests (inside all four = on the glass)."""
    w, d, h = footprint(p)
    ax = 0 if w > d else 1
    lo = (p["x"] if ax == 0 else p["y"]) + 0.25
    hi = (p["x"] + w if ax == 0 else p["y"] + d) - 0.25
    zlo, zhi = (p["z"] + 0.9) * PLATE, (p["z"] + h - 0.9) * PLATE
    return [lambda q: q[ax] - lo, lambda q: hi - q[ax], lambda q: q[2] - zlo, lambda q: zhi - q[2]]


def _split_glass(p, normal, pts):
    """Split one cell face of a window into (frame pieces, glass pieces), all convex, with no overlap."""
    if p["piece"] != "window_1x2x2" or normal not in _pane_normals(p):
        return [pts], []
    frame, rest = [], pts
    for f in _pane_sides(p):
        if len(rest) < 3:
            break
        outside = _clip(rest, lambda q, f=f: -f(q))
        if len(outside) >= 3 and _area2d(outside) > 1e-6:
            frame.append(outside)
        rest = _clip(rest, f)
    glass = [rest] if len(rest) >= 3 and _area2d(rest) > 1e-6 else []
    return frame, glass


def _hull(points):
    """Convex hull (monotone chain) of 2D points."""
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return lower[:-1] + upper[:-1]


def bounds(pieces):
    """2D bounding box of the pieces' pictures (with studs), for giving every page the same framing."""
    xs, ys = [], []
    for p in pieces:
        w, d, h = footprint(p)
        for a in (p["x"], p["x"] + w):
            for b in (p["y"], p["y"] + d):
                for c in (p["z"] * PLATE, (p["z"] + h) * PLATE + STUD_H):
                    x, y = project(a, b, c)
                    xs.append(x)
                    ys.append(y)
    return min(xs), max(xs), min(ys), max(ys)


def frame(ax, box, pad=0.3):
    x0, x1, y0, y1 = box
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
