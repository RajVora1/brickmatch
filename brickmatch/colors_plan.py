"""Pick real colors from the LEGO Classic 10698 box for each build, and print a shopping-list style parts list.

Builds only say which piece types they need. This picks colors the box actually has
(configs/box_10698_colors.yaml): colors already given in a build's layout first, then as few other colors as
possible, so each piece type in a build looks as uniform as the box allows. Each build is planned on its own,
from a full box.

    python -m brickmatch.colors_plan            # every build, as a Markdown table
    python -m brickmatch.colors_plan house_hut  # one build
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

from brickmatch.instructions import NAMES
from brickmatch.match import load_builds

ROOT = Path(__file__).resolve().parent.parent
BOX = yaml.safe_load((ROOT / "configs/box_10698_colors.yaml").read_text())


def _box_name(color_id):
    """'light_bluish_gray' -> 'Light Bluish Gray' (layout color ids to BrickLink names)."""
    return color_id.replace("_", " ").title() if color_id else None


def plan(build, box=None):
    """{piece id: Counter(color: count)} for one build. Raises ValueError if the box can't cover it."""
    box = box or BOX
    wanted = Counter((p["piece"], _box_name(p.get("color"))) for p in build.get("layout") or [])
    out = {}
    for part in build["parts"]:
        piece, need = part["piece"], part["count"]
        stock = Counter(box.get(piece, {}))
        got = Counter()
        # 1. Colors the layout asks for, as far as the box has them.
        for (pc, color), n in sorted(wanted.items(), key=lambda t: -t[1]):
            if pc == piece and color in stock and need > sum(got.values()):
                take = min(n, stock[color], need - sum(got.values()))
                got[color] += take
                stock[color] -= take
        # 2. The rest: one color if any has enough, else the biggest colors first.
        left = need - sum(got.values())
        if left:
            enough = [c for c, n in stock.items() if n >= left]
            if enough:
                c = max(enough, key=lambda c: (got[c] > 0, stock[c]))
                got[c] += left
                stock[c] -= left
                left = 0
            for c, n in sorted(stock.items(), key=lambda t: -t[1]):
                if not left:
                    break
                take = min(n, left)
                if take:
                    got[c] += take
                    left -= take
        if left:
            raise ValueError(f"{build['id']} needs {need} {piece}, the box has {sum(box.get(piece, {}).values())}")
        out[piece] = got
    return out


def markdown(builds):
    lines = []
    for b in builds:
        p = plan(b)
        total = sum(part["count"] for part in b["parts"])
        lines += [f"### {b['name']} (`{b['id']}`, {total} pieces)", "", "| Piece | How many | Colors |", "|---|---|---|"]
        for piece, colors in sorted(p.items(), key=lambda t: -sum(t[1].values())):
            cs = ", ".join(f"{n} {c.lower()}" for c, n in colors.most_common())
            lines.append(f"| {NAMES.get(piece, piece)} | {sum(colors.values())} | {cs} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build", nargs="?", help="build id; leave out for all builds")
    args = ap.parse_args()
    builds = [b for b in load_builds() if args.build in (None, b["id"])]
    print(markdown(builds))
