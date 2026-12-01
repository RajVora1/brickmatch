"""Pick real colors from the LEGO Classic 10698 box for each build, and print a shopping-list style parts list.

Builds only say which piece types they need. This picks colors the box actually has
(configs/box_10698_colors.yaml): colors already given in a build's layout first, then as few other colors as
possible, so each piece type in a build looks as uniform as the box allows. Each build is planned on its own,
from a full box.

    python -m brickmatch.colors_plan            # every build, as a Markdown table
    python -m brickmatch.colors_plan house_hut  # one build
    python -m brickmatch.colors_plan --by-color # one color at a time, for sorting through the box
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

from brickmatch.match import load_builds

ROOT = Path(__file__).resolve().parent.parent
BOX = yaml.safe_load((ROOT / "configs/box_10698_colors.yaml").read_text())


PARTS = {p["id"]: p["part"] for p in yaml.safe_load((ROOT / "configs/pieces.yaml").read_text())["pieces"]}
# What kind of piece it is, in words, so a 1x2 brick and a 1x2 plate can't be mixed up.
KIND = {
    "brick": ("Brick", "tall"),
    "plate": ("Plate", "flat, a third as tall as a brick"),
    "slope45": ("Slope", "roof piece"),
    "slope_inv45": ("Inverted slope", "upside-down roof piece"),
    "arch": ("Arch", "curved cut-out underneath"),
    "window": ("Window", "with clear glass"),
}


NEW = {"brick_2x3", "slope45_2x4", "slope_inv45_2x2", "arch_1x4", "window_1x2x2"}  # added 2026-11-30


def label(piece):
    """e.g. '**Brick** 1x2 (tall, part 3004)' or '**Plate** 1x2 (flat, a third as tall as a brick, part 3023)'."""
    kind, size = piece.rsplit("_", 1)
    word, note = KIND.get(kind, (kind.title(), ""))
    text = f"**{word}** {size} ({note}, part {PARTS.get(piece, '?')})" if note else f"**{word}** {size}"
    return text + (" *new*" if piece in NEW else "")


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
            lines.append(f"| {label(piece)} | {sum(colors.values())} | {cs} |")
        lines.append("")
    return "\n".join(lines)


def by_color(builds):
    """Markdown grouped by color, so you can go through the box one color at a time.

    Part 1: for each color, each piece type, the most any one build needs (builds are made one at a time) and which
    builds use it. Part 2: each build's parts grouped by color.
    """
    plans = {b["id"]: plan(b) for b in builds}
    names = {b["id"]: b["name"] for b in builds}
    most, users = Counter(), {}
    for bid, pl in plans.items():
        for piece, colors in pl.items():
            for c, n in colors.items():
                most[(c, piece)] = max(most[(c, piece)], n)
                users.setdefault((c, piece), []).append(names[bid])
    colors = sorted({c for c, _ in most}, key=lambda c: (-sum(n for (cc, _), n in most.items() if cc == c), c))
    lines = ["## Part 1: each color across all builds", "",
             "\"Most needed\" is the most any one build uses, since you build one at a time.", ""]
    for c in colors:
        rows = sorted(((piece, n) for (cc, piece), n in most.items() if cc == c), key=lambda t: -t[1])
        lines += [f"### {c}", "", "| Piece | Most needed | Used in |", "|---|---|---|"]
        for piece, n in rows:
            lines.append(f"| {label(piece)} | {n} | {', '.join(sorted(users[(c, piece)]))} |")
        lines.append("")
    lines += ["## Part 2: each build, color by color", ""]
    for b in builds:
        pl = plans[b["id"]]
        total = sum(part["count"] for part in b["parts"])
        lines += [f"### {b['name']} ({total} pieces)", ""]
        per = {}
        for piece, cs in pl.items():
            for c, n in cs.items():
                per.setdefault(c, []).append((piece, n))
        for c in sorted(per, key=lambda c: -sum(n for _, n in per[c])):
            items = ", ".join(f"{n} x {label(pc)}" for pc, n in sorted(per[c], key=lambda t: -t[1]))
            lines.append(f"- **{c}**: {items}")
        lines.append("")
    return "\n".join(lines)


NOTE = """**Brick or plate?** Every line says what kind of piece it is. A **Brick** is the normal tall piece. A **Plate** is
flat, a third as tall as a brick. They can have the same size (Brick 1x2 and Plate 1x2), so check the height. The part number is
often moulded in tiny print on the piece, inside or on the side. The only plate in these builds is **Plate 1x2** (part 3023).
The 5 newest pieces are marked *new*.
"""
ORDER = ["tower", "wall", "bridge", "house"]


def write_docs():
    """Rewrite docs/parts-and-colors.md and docs/builds-by-color.md from the current builds."""
    builds = sorted(load_builds(), key=lambda b: (ORDER.index(b["category"]), b["name"]))
    n = len(builds)
    head1 = f"""# Parts and colors for every BrickMatch build

All {n} builds, with the colors to pull from your LEGO Classic Large Creative Brick Box (10698). Every build here
can be made from **one box**, in real colors the box has (checked against the BrickLink 10698 inventory). Each build is
planned on its own from a full box, so you can build any one of them, but not all {n} at the same time.

Where a build's pictures use a color the box has, the list keeps it (for example the townhouse's yellow and magenta
roof). Otherwise it picks as few colors as possible per piece. Any color works for the structure, so swap freely.

{NOTE}
"""
    parts = [head1]
    titles = {"tower": "## Towers", "wall": "## Walls", "bridge": "## Bridges", "house": "## Houses"}
    for cat in ORDER:
        parts += [titles[cat] + "\n", markdown([b for b in builds if b["category"] == cat])]
    parts.append("\nGenerated by `python -m brickmatch.colors_plan --write-docs`. "
                 "Box counts are in `configs/box_10698_colors.yaml`.\n")
    (ROOT / "docs/parts-and-colors.md").write_text("\n".join(parts))
    head2 = f"""# Builds by color

The parts for all {n} builds, sorted by color so you can go through your LEGO Classic Large Creative Brick Box
(10698) one color at a time. Every build fits in one box, in real box colors. Colors are a suggestion: any color
works for the structure.

- **Part 1** goes color by color. For each piece it gives the most any one build needs, and which builds use it.
- **Part 2** goes build by build, with each build's pieces grouped by color.

{NOTE}
"""
    (ROOT / "docs/builds-by-color.md").write_text(
        head2 + by_color(builds) + "\nGenerated by `python -m brickmatch.colors_plan --write-docs`.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build", nargs="?", help="build id; leave out for all builds")
    ap.add_argument("--by-color", action="store_true", help="group by color instead of by piece")
    ap.add_argument("--write-docs", action="store_true", help="rewrite docs/parts-and-colors.md and builds-by-color.md")
    args = ap.parse_args()
    if args.write_docs:
        write_docs()
        raise SystemExit
    builds = [b for b in load_builds() if args.build in (None, b["id"])]
    print(by_color(builds) if args.by_color else markdown(builds))
