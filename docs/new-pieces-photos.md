# Photos for the 5 new pieces

On 2026-11-30 five piece types joined tier 1, bringing it to 13. The model can't recognize them until it has seen
photos of them, so this is the photo list. It works the same way as the first round (`docs/labeling-guide.md`,
`docs/box-labeling.md`, `docs/real-crops.md`).

| Piece id | What it is | In your 10698 box |
|---|---|---|
| `brick_2x3` | Brick 2x3 (3002) | 20: 8 black, 4 blue, 4 lime, 4 reddish brown |
| `slope45_2x4` | Slope 45 2x4, the wide roof slope (3037) | 8: 4 magenta, 4 yellow |
| `slope_inv45_2x2` | Inverted slope 2x2, studs on top and angled underneath (3660) | 18: 4 lime, 4 medium azure, 4 reddish brown, 4 white, 2 tan |
| `arch_1x4` | Arch 1x4 (3659) | 4, all red |
| `window_1x2x2` | Window 1x2x2 with its clear glass clicked in (60592 + 60601) | 5: 3 white, 2 black |

Counts are from the BrickLink inventory for set 10698-1.

## 1. Single-type photos (about 30 photos)

For each new piece, take **6 photos** of all your copies of that piece, the same way as the first 8 types:

- Use every color you have in every photo, so the model learns the shape and not the color.
- Spread the pieces out so none touch. Turn some upside down and some on their side.
- Use 2 or 3 different backgrounds across the 6 photos (grey floor, carpet, bedsheet).
- Keep the glass in the windows.

Save them as `data/raw/single_type/<piece id>/<piece id>_01.jpg` to `_06.jpg`, for example
`data/raw/single_type/arch_1x4/arch_1x4_03.jpg`. Photo `_02` goes to validation and `_05` to test, the same as before.

Watch out for:

- **Arch 1x4.** All 4 are red, so the model could learn "red and long means arch". Put red 1x4 and 1x2 bricks in
  the mixed piles below so it has to look at the cut-out underneath.
- **Brick 2x3.** It's easy to confuse with 2x2 and 2x4. Include some photos taken from above where the studs show.
- **Inverted slope.** From above it looks like a 2x2 brick. Turn about half of them on their side or upside down
  so the angled underside shows.

## 2. Mixed piles (5 piles, 15 photos)

Make **5 new piles** (pile 11 to 15). Each one mixes some new pieces with some of the first 8 types, about 10 to 20
pieces per pile. Take **3 photos** of each pile from different angles, and write down the count of each type. In
at least 2 piles, let some pieces touch or overlap a little.

Piles 14 and 15 are held out as the test set, so put **every new piece in at least one of piles 11 to 13 and
at least one of piles 14 and 15**.

Save them as `data/raw/my_piles/pile_011_1.jpg` and so on, and add a row per photo to
`data/raw/my_piles/counts.json` using the piece ids above. Send them in the project chat with the counts as
the caption, like before.

## 3. Boxes and training

1. Draw boxes on the 15 new pile photos in Label Studio (`docs/box-labeling.md`). The detector still has one
   class, "piece", so nothing changes there.
2. Crop the single-type photos and clean the crops (`docs/real-crops.md`). Every split needs a folder for all
   13 types.
3. Retrain the classifier once with all 13 types, including the pile crops. Keep the test piles' photos out of
   training.

The builds that use the new pieces (`house_townhouse`, `house_arch_cottage`, `tower_lookout`, `bridge_arch`,
`wall_gate`, `tower_belfry`) work right away if you type your counts into the demo's "Check your pieces" table.
They don't have to wait for the retrain.
