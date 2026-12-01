"""Sanity checks for builds/builds.json. Run with `python -m pytest tests` or `python tests/test_builds.py`."""
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brickmatch.instructions import check_layout, first_stuck_step, make_steps, step_text  # noqa: E402
from brickmatch.match import load_builds, rank_builds  # noqa: E402

PIECES = yaml.safe_load((ROOT / "configs" / "pieces.yaml").read_text())["pieces"]
TIER1 = {p["id"] for p in PIECES if p["tier"] == 1}
IN_BOX = {p["id"]: p["in_box"] for p in PIECES}
CATEGORIES = {"tower", "wall", "bridge", "house"}


def test_builds_use_tier1_pieces_only():
    for b in load_builds():
        for p in b["parts"]:
            assert p["piece"] in TIER1, f"{b['id']} uses {p['piece']}, not a tier-1 piece"
            assert p["count"] > 0


def test_every_build_fits_in_one_box():
    """Each build can be made from one LEGO Classic Large Creative Brick Box (10698)."""
    for b in load_builds():
        for p in b["parts"]:
            assert p["count"] <= IN_BOX[p["piece"]], f"{b['id']} needs {p['count']} {p['piece']}, box has {IN_BOX[p['piece']]}"


def test_new_shapes_rest_on_the_right_studs():
    # An inverted slope only reaches down on its back row, so it can't sit on a brick under its overhang.
    inv = {"id": "i", "parts": [{"piece": "brick_1x2", "count": 1}, {"piece": "slope_inv45_2x2", "count": 1}],
           "layout": [{"piece": "brick_1x2", "x": 0, "y": 1, "z": 0, "rot": 0},
                      {"piece": "slope_inv45_2x2", "x": 0, "y": 0, "z": 3, "rot": 0}]}
    assert check_layout(inv) == []
    inv["layout"][0]["y"] = 0  # brick under the overhang row instead
    assert any("not pressed onto" in m for m in check_layout(inv))
    # An arch stands on its two ends; a brick under the opening doesn't hold it up.
    arch = {"id": "a", "parts": [{"piece": "brick_1x2", "count": 1}, {"piece": "arch_1x4", "count": 1}],
            "layout": [{"piece": "brick_1x2", "x": 1, "y": 0, "z": 0, "rot": 0},
                       {"piece": "arch_1x4", "x": 0, "y": 0, "z": 3, "rot": 0}]}
    assert any("not pressed onto" in m for m in check_layout(arch))


def test_ids_unique_and_categories_known():
    builds = load_builds()
    assert len({b["id"] for b in builds}) == len(builds)
    assert {b["category"] for b in builds} == CATEGORIES


def test_exact_inventory_gives_full_coverage():
    for b in load_builds():
        inv = {p["piece"]: p["count"] for p in b["parts"]}
        top = {r["id"]: r for r in rank_builds(inv)}
        assert top[b["id"]]["coverage"] == 1.0 and top[b["id"]]["missing"] == {}



def test_layouts_are_buildable():
    """Every build has a layout that matches its parts list, with no overlapping pieces and nothing floating."""
    for b in load_builds():
        assert b.get("layout"), f"{b['id']} has no layout"
        assert check_layout(b) == [], f"{b['id']}: {check_layout(b)}"


def test_layout_checks_catch_mistakes():
    good = {"id": "t", "parts": [{"piece": "brick_2x2", "count": 2}],
            "layout": [{"piece": "brick_2x2", "x": 0, "y": 0, "z": 0, "rot": 0},
                       {"piece": "brick_2x2", "x": 1, "y": 0, "z": 3, "rot": 0}]}
    assert check_layout(good) == []
    overlap = {**good, "layout": [good["layout"][0], {**good["layout"][1], "z": 1}]}
    assert any("overlaps" in m for m in check_layout(overlap))
    floating = {**good, "layout": [good["layout"][0], {**good["layout"][1], "x": 5}]}
    assert any("not pressed onto" in m for m in check_layout(floating))
    wrong_count = {**good, "parts": [{"piece": "brick_2x2", "count": 3}]}
    assert any("do not match" in m for m in check_layout(wrong_count))
    # Only the back row of a slope has studs, so a brick on the sloped front row is floating.
    on_slope = {"id": "s", "parts": [{"piece": "slope45_2x1", "count": 1}, {"piece": "brick_1x1", "count": 1}],
                "layout": [{"piece": "slope45_2x1", "x": 0, "y": 0, "z": 0, "rot": 0},
                           {"piece": "brick_1x1", "x": 0, "y": 0, "z": 3, "rot": 0}]}
    assert any("not pressed onto" in m for m in check_layout(on_slope))
    on_slope["layout"][1]["y"] = 1
    assert check_layout(on_slope) == []


def test_steps_check_off_owned_pieces_in_order():
    wall = next(b for b in load_builds() if b["id"] == "wall_low")
    steps = make_steps(wall, {"brick_1x4": 6, "brick_1x2": 2})
    assert [s["z"] for s in steps] == [0, 3, 6, 9]
    assert sum(len(s["pieces"]) for s in steps) == 10
    assert first_stuck_step(steps) == 4  # the last row's two 1x2 bricks are the missing ones
    assert first_stuck_step(make_steps(wall, {"brick_1x4": 6, "brick_1x2": 4})) is None
    assert all(p["owned"] is None for s in make_steps(wall) for p in s["pieces"])
    # Each piece gets a number and a place in words, counted from the front-left of the build.
    first = make_steps(wall)[1]["pieces"]
    assert [p["n"] for p in first] == [1, 2, 3]
    assert first[1]["where"] == "left to right over columns 3-6, row 1 (front)"
    assert step_text(steps[3])[2] == "✗ 3. Brick 1 x 2: left to right over columns 7-8, row 1 (front) (missing)"



def test_booklet_steps_are_small_and_cover_every_piece():
    from brickmatch.booklet import booklet_steps  # noqa: PLC0415
    for b in load_builds():
        steps = booklet_steps(b)
        assert all(1 <= len(s["pieces"]) <= 4 for s in steps)
        assert sum(len(s["pieces"]) for s in steps) == len(b["layout"])
        heights = [p["z"] for s in steps for p in s["pieces"]]
        assert heights == sorted(heights)  # never build under something already placed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print(f"ok: {len(load_builds())} builds, by category {dict(Counter(b['category'] for b in load_builds()))}, "
          f"{sum(bool(b.get('layout')) for b in load_builds())} with step-by-step layouts")


def test_every_build_has_a_color_plan_from_one_box():
    """The box has enough pieces in real colors for each build (see brickmatch/colors_plan.py)."""
    from brickmatch.colors_plan import BOX, plan  # noqa: PLC0415
    for b in load_builds():
        for piece, colors in plan(b).items():
            for color, n in colors.items():
                assert n <= BOX[piece][color], f"{b['id']}: {n} {color} {piece}, box has {BOX[piece][color]}"
            assert sum(colors.values()) == next(p["count"] for p in b["parts"] if p["piece"] == piece)
