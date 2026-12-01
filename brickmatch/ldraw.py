"""Export a build to LDraw (.ldr), the open file format used by LEGO CAD programs.

LDraw files open in LeoCAD, LDView, LPub3D (instruction booklets) and BrickLink Studio. Each placed piece becomes
one "type 1" line: color, position, rotation and the official LDraw part file (configs/pieces.yaml already uses
LDraw part numbers). A `0 STEP` line ends each booklet step, so those programs show the same steps as our booklet.

    python -m brickmatch.ldraw house_townhouse --out townhouse.ldr

LDraw units: a stud is 20 LDU wide, a plate 8 LDU tall, and -Y points up. A part's origin is the middle of its top
(for slopes, the middle of the stud row), so each piece is moved from our corner-stud layout to that origin.
Colors come from brickmatch.colors_plan, so the model uses colors the 10698 box really has.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from brickmatch.booklet import booklet_steps
from brickmatch.colors_plan import _box_name, plan
from brickmatch.instructions import footprint, get_build

# Our piece id -> LDraw part file. Some old numbers moved to a new file in the LDraw library.
PART_FILE = {
    "brick_1x1": "3005.dat", "brick_1x2": "3004.dat", "brick_1x4": "3010.dat", "brick_2x2": "3003.dat",
    "brick_2x3": "3002.dat", "brick_2x4": "3001.dat", "plate_1x2": "3023.dat",
    "slope45_2x1": "3040b.dat", "slope45_2x2": "3039.dat", "slope45_2x4": "3037.dat",
    "slope_inv45_2x2": "3660.dat", "arch_1x4": "3659.dat", "window_1x2x2": "60592c01.dat",  # frame + glass
}
# Where the part's origin is, measured from the middle of its footprint at rot 0, in LDU (x, z).
# LDraw slopes have their origin over the stud row, which is the back row (+Z) of the footprint.
ORIGIN_SHIFT = {"slope45_2x1": (0, 10), "slope45_2x2": (0, 10), "slope45_2x4": (0, 10), "slope_inv45_2x2": (0, 10)}
# BrickLink color name -> LDraw color code.
LDRAW_COLOR = {
    "Black": 0, "Blue": 1, "Green": 2, "Red": 4, "Bright Pink": 29, "Yellow": 14, "White": 15, "Tan": 19,
    "Light Bluish Gray": 71, "Dark Bluish Gray": 72, "Reddish Brown": 70, "Orange": 25, "Lime": 27, "Magenta": 26,
    "Dark Red": 320, "Dark Azure": 321, "Medium Azure": 322, "Medium Lavender": 324, "Medium Nougat": 84,
    "Bright Light Yellow": 226, "Bright Light Orange": 191, "Dark Blue": 272, "Dark Green": 288, "Dark Tan": 28,
    "Dark Purple": 85, "Dark Pink": 5, "Bright Green": 10, "Yellowish Green": 326, "Trans-Clear": 47,
    "Trans-Red": 36,
}
STUD, PLATE = 20, 8


def _rotation(rot):
    """3x3 matrix for turning `rot` degrees counterclockwise seen from above (LDraw: X right, Y down, Z back)."""
    c, s = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[rot]
    return [[c, 0, -s], [0, 1, 0], [s, 0, c]]


def _colors(build):
    """A real box color for every placed piece: the layout's own color when the plan has it, else what's left."""
    left = {piece: Counter(cs) for piece, cs in plan(build).items()}
    colors = [None] * len(build["layout"])
    for i, p in enumerate(build["layout"]):
        c = _box_name(p.get("color"))
        if left[p["piece"]][c] > 0:
            colors[i] = c
            left[p["piece"]][c] -= 1
    for i, p in enumerate(build["layout"]):
        if colors[i] is None:
            c = next(c for c, n in left[p["piece"]].most_common() if n > 0)
            colors[i] = c
            left[p["piece"]][c] -= 1
    return colors


def line(p, color_code):
    """One LDraw 'type 1' line for a placed piece."""
    w, d, h = footprint(p)
    rot = p.get("rot", 0)
    m = _rotation(rot)
    ox, oz = ORIGIN_SHIFT.get(p["piece"], (0, 0))
    x = (p["x"] + w / 2) * STUD + m[0][0] * ox + m[0][2] * oz
    z = (p["y"] + d / 2) * STUD + m[2][0] * ox + m[2][2] * oz
    y = -(p["z"] + h) * PLATE
    nums = [x, y, z] + [v for row in m for v in row]
    return f"1 {color_code} " + " ".join(f"{v:g}" for v in nums) + f" {PART_FILE[p['piece']]}"


def to_ldr(build, max_pieces=4):
    """The whole build as LDraw text, with one STEP per booklet step."""
    colors = _colors(build)
    index = {id(p): i for i, p in enumerate(build["layout"])}
    by_spot = defaultdict(list)
    for i, p in enumerate(build["layout"]):
        by_spot[(p["piece"], p["x"], p["y"], p["z"], p.get("rot", 0))].append(i)
    out = [f"0 {build['name']}", f"0 Name: {build['id']}.ldr", "0 Author: BrickMatch (brickmatch/ldraw.py)",
           "0 !LDRAW_ORG Unofficial_Model", ""]
    for step in booklet_steps(build, None, max_pieces):
        for p in step["pieces"]:
            i = index.get(id(p))
            if i is None:  # booklet_steps copies the pieces, so find the original by its spot
                i = by_spot[(p["piece"], p["x"], p["y"], p["z"], p.get("rot", 0))][0]
            out.append(line(build["layout"][i], LDRAW_COLOR[colors[i]]))
        out.append("0 STEP")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build", help="build id, e.g. house_townhouse")
    ap.add_argument("--out", help="file to write (default: <build id>.ldr)")
    args = ap.parse_args()
    b = get_build(args.build)
    path = Path(args.out or f"{b['id']}.ldr")
    path.write_text(to_ldr(b))
    print(f"Wrote {path}: {len(b['layout'])} pieces.")
