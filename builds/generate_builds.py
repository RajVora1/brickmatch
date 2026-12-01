"""Procedural generator for the BrickMatch builds that use the newer pieces.

The first 24 builds in builds/builds.json were laid out by hand. The builds below are made by this script instead:
each one is a short recipe (where the walls, windows, doors and roof go), and helper functions fill every wall
layer with real bricks, staggering the joints from one layer to the next like a real brick wall.
Every generated build is checked with brickmatch.instructions.check_layout (no overlaps, nothing floating,
parts list matches) before it is written.

    python builds/generate_builds.py          # rewrite the generated builds in builds/builds.json
    python builds/generate_builds.py --check  # only check that builds.json matches this script
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brickmatch.instructions import check_layout  # noqa: E402


class B:
    def __init__(self):
        self.L = []

    def put(self, piece, x, y, z, rot=0, color=None):
        d = {"piece": piece, "x": x, "y": y, "z": z, "rot": rot}
        if color:
            d["color"] = color
        self.L.append(d)

    def fill(self, seg, ax, z, par, color):
        """Fill a straight run of cells with 1x4s (even courses) or 1x2s (odd courses), then 1x2/1x1."""
        sizes, left = [], len(seg)
        big = 2 if par % 2 else 4
        while left >= big:
            sizes.append(big); left -= big
        while left >= 2:
            sizes.append(2); left -= 2
        if left:
            sizes.append(1)
        i = 0
        for s in sizes:
            x, y = seg[i]
            self.put(f"brick_1x{s}", x, y, z, 0 if ax else 90, color)
            i += s

    def runs(self, cells, ax, z, par, skip, color):
        seg = []
        for c in cells + [None]:
            if c is not None and c not in skip:
                seg.append(c); continue
            if seg:
                self.fill(seg, ax, z, par, color)
            seg = []

    def ring(self, x0, x1, y0, y1, z, par, skip=(), color=None):
        """One course of a 1-thick rectangular wall; corners alternate between the x and y walls."""
        skip = set(skip)
        if par % 2 == 0:
            for y in (y0, y1):
                self.runs([(x, y) for x in range(x0, x1 + 1)], True, z, par, skip, color)
            for x in (x0, x1):
                self.runs([(x, y) for y in range(y0 + 1, y1)], False, z, par, skip, color)
        else:
            for x in (x0, x1):
                self.runs([(x, y) for y in range(y0, y1 + 1)], False, z, par, skip, color)
            for y in (y0, y1):
                self.runs([(x, y) for x in range(x0 + 1, x1)], True, z, par, skip, color)

    def line(self, x0, x1, y, z, par, skip=(), color=None):
        """One course of a straight 1-thick wall along x; odd courses start with a 1x1 so joints stagger."""
        cells = [(x, y) for x in range(x0, x1 + 1)]
        if par % 2 and cells[0] not in skip:
            self.put("brick_1x1", x0, y, z, 0, color)
            cells = cells[1:]
        self.runs(cells, True, z, 0, set(skip), color)

    def build(self, id, name, category, description):
        parts = Counter(p["piece"] for p in self.L)
        b = {"id": id, "name": name, "category": category, "description": description,
             "parts": [{"piece": k, "count": v} for k, v in sorted(parts.items())], "layout": self.L}
        probs = check_layout(b)
        assert not probs, (id, probs)
        return b


def townhouse():
    t = B()
    for x in (1, 3, 5):
        t.put("brick_2x3", x, -3, 0, 90, "reddish_brown")
    for x in (1, 4):
        t.put("brick_2x3", x, -2, 3, 0, "reddish_brown")
    win_g, door = {(1, 0), (2, 0), (5, 0), (6, 0)}, {(3, 0), (4, 0)}
    for c in range(6):
        skip = set()
        if c in (2, 3): skip |= win_g | door
        if c == 4: skip |= door
        if c == 5: skip |= {(2, 0), (3, 0), (4, 0), (5, 0)}
        t.ring(0, 7, 0, 5, 3 * c, c, skip, "tan")
    t.put("window_1x2x2", 1, 0, 6, 0, "black")
    t.put("window_1x2x2", 5, 0, 6, 0, "black")
    t.put("arch_1x4", 2, 0, 15, 0, "red")
    for x in (0, 2, 4, 6):
        t.put("slope_inv45_2x2", x, -1, 18, 0, "white")
        t.put("slope_inv45_2x2", x, 5, 18, 180, "medium_azure")
    for x in (0, 4):
        for y in (1, 3):
            t.put("brick_2x4", x, y, 18, 0, "white")
    win_u = {(1, -1), (2, -1), (5, -1), (6, -1), (7, 2), (7, 3)}
    for c in range(4):
        t.ring(0, 7, -1, 6, 21 + 3 * c, c, win_u if c in (1, 2) else set(), "medium_azure")
    t.put("window_1x2x2", 1, -1, 24, 0, "white")
    t.put("window_1x2x2", 5, -1, 24, 0, "white")
    t.put("window_1x2x2", 7, 2, 24, 90, "white")
    for x in (0, 4):
        t.put("slope45_2x4", x, -1, 33, 0, "yellow")
        t.put("slope45_2x4", x, 5, 33, 180, "magenta")
        for y in (1, 3):
            t.put("brick_2x4", x, y, 33, 0, "medium_azure")
        t.put("slope45_2x4", x, 1, 36, 0, "yellow")
        t.put("slope45_2x4", x, 3, 36, 180, "magenta")
    for z in (39, 42, 45):
        t.put("brick_2x2", 5, 2, z, 0, "dark_red")
    return t.build("house_townhouse", "Townhouse", "house",
                   "Two-storey townhouse: arched front door up two porch steps, five windows, an upper floor that "
                   "overhangs front and back on inverted slopes, a big two-colour roof and a chimney.")


def arch_cottage():
    t = B()
    t.put("brick_2x3", 1, -2, 0, 0, "black")  # doorstep
    door = {(2, 0), (3, 0)}
    for c in range(4):
        skip = set(door) if c < 3 else {(1, 0), (2, 0), (3, 0), (4, 0)}
        if c in (1, 2):
            skip |= {(0, 1), (0, 2), (5, 1), (5, 2)}
        t.ring(0, 5, 0, 3, 3 * c, c, skip, "white")
    t.put("arch_1x4", 1, 0, 9, 0, "red")
    t.put("window_1x2x2", 0, 1, 3, 90, "black")
    t.put("window_1x2x2", 5, 1, 3, 90, "black")
    t.put("slope45_2x4", 0, 0, 12, 0, "yellow")
    t.put("slope45_2x2", 4, 0, 12, 0, "blue")
    t.put("slope45_2x4", 0, 2, 12, 180, "yellow")
    t.put("slope45_2x2", 4, 2, 12, 180, "blue")
    return t.build("house_arch_cottage", "Arched-door cottage", "house",
                   "Small white cottage with a red arched front door, a window on each side, a doorstep and a "
                   "roof of wide 2x4 slopes.")


def lookout_tower():
    t = B()
    for c in range(5):  # solid 4x4 shaft
        for k in (0, 2):  # turn every other course so the halves are tied together
            if c % 2 == 0:
                t.put("brick_2x4", 1, 1 + k, 3 * c, 0, "light_bluish_gray")
            else:
                t.put("brick_2x4", 1 + k, 1, 3 * c, 90, "light_bluish_gray")
    z = 15
    t.put("slope_inv45_2x2", 1, 0, z, 0, "white")
    t.put("slope_inv45_2x2", 3, 0, z, 0, "white")
    t.put("slope_inv45_2x2", 1, 4, z, 180, "white")
    t.put("slope_inv45_2x2", 3, 4, z, 180, "white")
    t.put("slope_inv45_2x2", 0, 2, z, 270, "lime")
    t.put("slope_inv45_2x2", 4, 2, z, 90, "lime")
    t.put("brick_2x2", 2, 2, z, 0, "light_bluish_gray")
    # Battlements round the edge of the cross-shaped lookout.
    for x, y in [(1, 0), (4, 0), (1, 5), (4, 5), (0, 2), (0, 3), (5, 2), (5, 3)]:
        t.put("brick_1x1", x, y, 18, 0, "red")
    return t.build("tower_lookout", "Lookout tower", "tower",
                   "Solid grey tower whose top flares out on inverted slopes into a wide lookout with battlements.")


def arch_bridge():
    t = B()
    for x in (0, 4, 8):  # three pillars
        for c in range(3):
            t.put("brick_2x2", x, 0, 3 * c, 0, "tan")
    for y in (0, 1):
        t.put("arch_1x4", 1, y, 9, 0, "red")
        t.put("arch_1x4", 5, y, 9, 0, "red")
    t.put("brick_1x2", 0, 0, 9, 90, "tan")
    t.put("brick_1x2", 9, 0, 9, 90, "tan")
    t.put("brick_2x4", 0, 0, 12, 0, "light_bluish_gray")
    t.put("brick_2x4", 4, 0, 12, 0, "light_bluish_gray")
    t.put("brick_2x2", 8, 0, 12, 0, "light_bluish_gray")
    for y in (0, 1):  # railing posts
        for x in (0, 3, 6, 9):
            t.put("brick_1x1", x, y, 15, 0, "white")
    return t.build("bridge_arch", "Arch bridge", "bridge",
                   "Two red arches side by side on three tan pillars, with a grey deck and railing posts.")


def gate_wall():
    t = B()
    t.put("brick_2x3", 0, 1, 0, 0, "blue")  # buttresses behind the wall
    t.put("brick_2x3", 9, 1, 0, 0, "blue")
    for c in range(5):
        skip = set()
        if c < 4:
            skip |= {(5, 0), (6, 0)}
        if c in (1, 2):
            skip |= {(1, 0), (2, 0), (9, 0), (10, 0)}
        if c == 4:
            skip |= {(4, 0), (5, 0), (6, 0), (7, 0)}
        t.line(0, 11, 0, 3 * c, c, skip, "light_bluish_gray")
    t.put("arch_1x4", 4, 0, 12, 0, "red")
    t.put("window_1x2x2", 1, 0, 3, 0, "black")
    t.put("window_1x2x2", 9, 0, 3, 0, "black")
    for x in range(0, 12, 2):  # battlements
        t.put("brick_1x1", x, 0, 15, 0, "light_bluish_gray")
    return t.build("wall_gate", "Castle gate wall", "wall",
                   "Grey castle wall with an arched gateway, two windows, battlements and buttresses behind.")


def roof_tower():
    t = B()
    for c in range(6):  # hollow 4x4 tower
        t.ring(0, 3, 0, 3, 3 * c, c, {(1, 0), (2, 0)} if c in (2, 3) else set(), "orange")
    t.put("window_1x2x2", 1, 0, 6, 0, "white")
    t.put("slope45_2x4", 0, 0, 18, 0, "magenta")
    t.put("slope45_2x4", 0, 2, 18, 180, "magenta")
    return t.build("tower_belfry", "Belfry tower", "tower",
                   "Hollow orange tower with a window near the top and a pointed roof of two wide 2x4 slopes.")


def castle_keep():
    t = B()
    gate = {(3, 0), (4, 0)}
    side_windows = {(0, 3), (0, 4), (7, 3), (7, 4)}
    for c in range(7):  # 8 x 8 hollow keep, 7 layers
        skip = set()
        if c < 4:
            skip |= gate
        if c == 4:
            skip |= {(2, 0), (3, 0), (4, 0), (5, 0)}
        if c in (2, 3):
            skip |= side_windows
        t.ring(0, 7, 0, 7, 3 * c, c, skip, "light_bluish_gray")
    t.put("arch_1x4", 2, 0, 12, 0, "red")
    t.put("window_1x2x2", 0, 3, 6, 90, "black")
    t.put("window_1x2x2", 7, 3, 6, 90, "black")
    z = 21
    # The top flares out one stud on every side on inverted slopes.
    for x in (0, 2, 4, 6):
        t.put("slope_inv45_2x2", x, -1, z, 0, "white")
        t.put("slope_inv45_2x2", x, 7, z, 180, "white" if x < 4 else "tan")
    for y in (1, 3, 5):
        t.put("slope_inv45_2x2", -1, y, z, 270, "lime")
        t.put("slope_inv45_2x2", 7, y, z, 90, "medium_azure")
    # Battlements every other stud round the outer edge.
    edge = [(x, -1) for x in range(0, 8, 2)] + [(x, 8) for x in range(1, 8, 2)]
    edge += [(-1, y) for y in range(2, 7, 2)] + [(8, y) for y in range(1, 7, 2)]
    for x, y in edge:
        t.put("brick_1x1", x, y, 24, 0, "light_bluish_gray")
    return t.build("tower_castle_keep", "Castle keep", "tower",
                   "Big square castle keep with an arched gate and two windows. Its top flares out on inverted "
                   "slopes into a wide walkway with battlements.")


def tower_bridge():
    t = B()

    def tower(x0, color, window_x):
        for c in range(9):  # 4 x 4 hollow tower, 9 layers
            skip = set()
            if c in (4, 5):
                skip |= {(window_x, 0), (window_x + 1, 0)}
            if c == 3:  # gaps where the arches rest on the wall below
                skip |= {(x0 + 3 if x0 == 0 else x0, 1), (x0 + 3 if x0 == 0 else x0, 2)}
            t.ring(x0, x0 + 3, 0, 3, 3 * c, c, skip, color)
        t.put("window_1x2x2", window_x, 0, 12, 0, "white")
        t.put("slope45_2x4", x0, 0, 27, 0, "yellow" if x0 == 0 else "magenta")
        t.put("slope45_2x4", x0, 2, 27, 180, "yellow" if x0 == 0 else "magenta")

    tower(0, "orange", 1)
    tower(10, "medium_azure", 11)
    for z in (0, 3, 6):  # middle pier
        t.put("brick_2x2", 6, 1, z, 0, "dark_red")
    for y in (1, 2):  # two arches side by side over each gap
        t.put("arch_1x4", 3, y, 9, 0, "red")
        t.put("arch_1x4", 7, y, 9, 0, "red")
    t.put("brick_2x4", 4, 1, 12, 0, "light_bluish_gray")  # road deck
    t.put("brick_2x2", 8, 1, 12, 0, "light_bluish_gray")
    for x in (4, 6, 7, 9):  # railing posts
        for y in (1, 2):
            t.put("brick_1x1", x, y, 15, 0, "white")
    # Front steps up to each tower.
    t.put("brick_2x3", 0, -2, 0, 0, "black")
    t.put("brick_2x3", 11, -2, 0, 0, "black")
    return t.build("bridge_tower", "Tower bridge", "bridge",
                   "Two tall towers with pointed roofs and windows, joined by a road deck on four red arches "
                   "and a middle pier.")


GENERATED = [townhouse, arch_cottage, lookout_tower, arch_bridge, gate_wall, roof_tower, castle_keep, tower_bridge]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check builds.json matches this script")
    args = ap.parse_args()
    path = ROOT / "builds/builds.json"
    data = json.loads(path.read_text())
    made = {b["id"]: b for b in (f() for f in GENERATED)}
    for b in made.values():
        print(f"{b['id']}: {len(b['layout'])} pieces")
    old = {b["id"]: b for b in data["builds"]}
    if args.check:
        stale = [i for i, b in made.items() if old.get(i) != b]
        raise SystemExit(f"out of date in builds.json: {stale}" if stale else "builds.json matches")
    data["builds"] = [made.pop(b["id"], b) for b in data["builds"]] + list(made.values())
    path.write_text(dump(data))


def dump(data):
    """Write builds.json the way it is laid out by hand: one part and one placed piece per line."""
    out = ["{", '  "_comment": ' + json.dumps(data["_comment"], ensure_ascii=False) + ",", '  "builds": [']
    blocks = []
    for b in data["builds"]:
        lines = ["    {"]
        for k in b:
            if k not in ("parts", "layout"):
                lines.append(f"      {json.dumps(k)}: {json.dumps(b[k], ensure_ascii=False)},")
        lines.append('      "parts": [')
        lines.append(",\n".join("        " + json.dumps(p) for p in b["parts"]))
        lines.append("      ]" + ("," if "layout" in b else ""))
        if "layout" in b:
            lines.append('      "layout": [')
            lines.append(",\n".join("        " + json.dumps(p) for p in b["layout"]))
            lines.append("      ]")
        lines.append("    }")
        blocks.append("\n".join(lines))
    out += [",\n".join(blocks), "  ]", "}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
