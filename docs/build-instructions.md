# Step-by-step build instructions

Each build in `builds/builds.json` has a parts list (what you need). To get instructions, a build also needs a
`layout`: where every piece goes. The code turns that into one step per layer, draws a picture of each step, and
checks off the pieces the detector found. None of this is machine learning. Like the matcher, it is plain code
that runs on the model's output.

All 24 builds have layouts. To make the parts fit a real build, a few descriptions changed (the parts lists did
not): Wall with window is 6 rows with a 2 x 3 window, Long bridge has a small hump in the middle, Step bridge
ends in a small lookout, Tiny house has its door on the side, Garage has a small back window, Cottage is 8x4,
and the Two-story house's 2x4 floor sticks out one stud on each side.

## What a step looks like

Each step is one layer. The picture has two halves:

- **Left:** the build so far in 3D. Earlier steps are white, this step's pieces are in color, and pieces you're
  missing are red and see-through.
- **Right:** a map of just this layer, seen from above, on a stud grid. Columns are numbered left to right and rows
  front to back. Grey squares are the studs you're building on. Slopes have an arrow pointing downhill.

Every new piece has a number, and the list below the picture uses the same numbers:

```
Step 2: 3 pieces, on top of step 1
  ✓ 1. Brick 1 x 2: left to right over columns 1-2, row 1 (front)
  ✓ 2. Brick 1 x 4: left to right over columns 3-6, row 1 (front)
  ✗ 3. Brick 1 x 2: left to right over columns 7-8, row 1 (front) (missing)
```

## The layout format

```json
{"piece": "brick_1x4", "x": 2, "y": 0, "z": 3, "rot": 0}
```

| Field | Meaning |
|---|---|
| `piece` | A tier-1 piece id from `configs/pieces.yaml` |
| `x`, `y` | The stud the piece's corner sits on, counted from 0. x runs left to right, y runs front to back. |
| `z` | Height in **plate units**. A plate is 1 tall and a brick or slope is 3, so bricks in row 2 have z=3, row 3 z=6. |
| `rot` | 0, 90, 180 or 270. Turning 90 or 270 swaps length and width (a 1x4 at rot 90 runs front to back). For slopes it sets which way the slope faces: 0 = down toward the front, 90 = right, 180 = back, 270 = left. |
| `color` | Optional, a color id from `configs/colors.yaml`. |

At rot 0, bricks and plates lie along x (a 1x4 covers x to x+3), and slopes are 2 deep along y with their studs
on the back row.

The newer shapes:

- **Slope 2x4**: like the 2x2 slope but 4 wide (4 along x, 2 deep at rot 0).
- **Inverted slope 2x2**: full 2x2 of studs on top, but only the back row reaches the bottom. The other row
  overhangs, angled underneath. `rot` sets which way the overhang points (0 = toward the front), like a slope.
  Only its back row can sit on studs below.
- **Arch 1x4**: 4 along x at rot 0. It stands on its two end studs, with an opening under the middle two.
- **Window 1x2x2**: 2 along x at rot 0 and 2 bricks tall (z grows by 6). The glass is drawn on its long sides.
- **Brick 2x3**: 3 along x, 2 deep at rot 0.

The `color` field can also use a few extra box colors for drawing only (magenta, lime, medium_azure,
reddish_brown, dark_red, orange, medium_nougat, dark_bluish_gray), listed in `brickmatch/instructions.py`.

The 3D viewer (below) reads this same format, so every build with a layout can be shown in 3D.

## Generated builds

The builds that use the newer pieces (townhouse, castle keep, tower bridge and five more) are made by
`builds/generate_builds.py` instead of by hand. Each one is a short recipe: the size of the walls, where the
windows, doors and arches go, and the roof. Helper functions fill every wall layer with 1x4 and 1x2 bricks,
switching which wall owns the corners and which brick size comes first on alternate layers, so joints don't line
up from one layer to the next (like a real brick wall). Every generated build goes through `check_layout` before
it's written. Run `python builds/generate_builds.py` after changing a recipe, and `--check` to see that
builds.json is up to date.

## How a booklet is made

1. **Layout**: every piece's position in `builds.json` (by hand or from the generator).
2. **Checks** (`check_layout` and the tests): no overlaps, nothing floating, parts list matches, fits in one box.
3. **Steps** (`make_steps`, `booklet_steps`): layers bottom to top, each split into steps of at most 4 pieces,
   back pieces first.
4. **Pictures** (`brickmatch/render.py`): each piece is cut into stud-sized cells, which are painted back to front
   (the painter's algorithm), so pieces never look like they're inside each other. Slopes, arches and windows
   are cells cut by a flat plane.
5. **Pages** (`brickmatch/booklet.py`): matplotlib lays out the cover, the step pages (parts box, step number,
   picture) and the parts list, and saves a PDF.

## Adding a new build

1. Build it for real (or sketch it on squared paper), one row at a time from the bottom.
2. For each piece, write down its corner stud, its row height in plate units, and its rotation.
3. Add the build to `builds/builds.json` with its `parts` and a `"layout": [...]`.
4. Run the checks: `python -m pytest tests`. They fail if the layout doesn't match the parts list, if two pieces
   overlap, or if a piece floats (isn't pressed onto studs below it; a slope only has studs on its back row, an inverted slope only reaches down on its back row, and an arch only on its ends). Another test checks the build fits in one 10698 box.
5. Look at the pictures:

```
python -m brickmatch.instructions wall_long --out steps/
```

Add `--have '{"brick_1x4": 6, "brick_1x2": 2}'` to see which pieces get checked off and where you'd get stuck.

## In the demo

Under the build table there is a **Step-by-step instructions** section. After **Find my pieces**, it switches to
the best-matching build. White pieces come from earlier steps, colored pieces are added in this
step, and red see-through pieces are the ones you're missing. Pieces are used up in step order, so when you're
short, the later steps are the ones marked missing.

## Known limits

- Step pictures are drawn from one fixed angle. The 3D viewer lets you turn the build around.
- A step is one whole layer. A layer with many pieces (a house wall has up to 8) could be split into smaller steps.
- The checks catch overlaps and floating pieces, but not a build that falls apart into two loose halves.
- Colors in the pictures come from the piece type unless the layout gives one. The checklist matches by type
  only, the same as the build matcher.

## LEGO-style booklets

`python -m brickmatch.booklet house_hut --out booklets/` makes a PDF that looks like a printed LEGO booklet:

- A cover page with the finished model.
- Small steps of at most 4 pieces. Each step has a parts box with "2x" counts, a big step number, and the model
  drawn with studs at the same scale on every page.
- A parts list page at the end.

Add `--have '{...}'` to mark missing pieces in red. All 24 booklets were checked page by page. The demo has a
download button for the booklet of the build you pick.

All the pictures (booklets and step pictures) are drawn by `brickmatch/render.py`. It cuts every piece into
stud-by-plate cells and paints them from back to front, so pieces never look like they're inside each other.
matplotlib's own 3D mode caused that problem, because it sorts whole faces by average depth.

## 3D viewer

`brickmatch/viewer.py` makes a small web page where you can turn a build around with the mouse (or a finger),
zoom in, and build it up layer by layer with a **Steps** slider. Pieces you're missing are red, see-through and
pulse slowly, so they stand out even next to red bricks you own. Hover over a piece to see its name, step and
where it goes. Turn on **Spin** to have it rotate by itself during a demo.

```
python -m brickmatch.viewer house_hut --have '{"brick_1x4": 4, "brick_1x2": 6, "brick_1x1": 2, "slope45_2x2": 1}'
```

saves `house_hut_3d.html`, which opens in any browser. In a Colab or Jupyter notebook it shows right in the
output:

```python
from brickmatch.viewer import show
show("house_hut", have={"brick_1x4": 4, "brick_1x2": 6, "brick_1x1": 2, "slope45_2x2": 1})
```

In the demo, the 3D view is at the top of the build section, with a download of the same page next to the booklet.

How it stays clean: the page draws with three.js (WebGL), which keeps a depth buffer, so for every pixel only the
surface nearest the camera is shown. Each piece is made in Python as a closed solid (a box, or a wedge-shaped
prism for slopes) pulled in by 0.012 studs on every side, so neighbouring pieces show a thin dark seam instead of
fighting over the same surface. Studs hidden under another piece are left out. `tests/test_viewer.py` checks that
every piece of all 24 builds is a closed solid in the right spot and that each slope is full height exactly over
its stud row.

The page loads three.js from the jsDelivr CDN, so it needs an internet connection.
