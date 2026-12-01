# Teach the model the 5 new pieces (13 types, step by step)

The 5 new types (brick 2x3, slope 2x4, inverted slope 2x2, arch 1x4, window 1x2x2) are in `configs/pieces.yaml`,
but the models have never seen them. This guide takes you from photos to one retrain with all 13 types, with a
before-vs-after on piles that were never trained on. The pile-crop part works like
`docs/pile-retraining.md`, and this guide points there for details.

**Order:** photos → boxes → retrain the detector → crops of the new pieces → label the pile crops → retrain
the classifier → before vs after.

**Split by pile.** It's the same as before, plus the new piles:

| Piles | Detector | Classifier |
|---|---|---|
| 1-6, 8, 11, 12, 13 | train | train (pile 1: val) |
| 7, 9, 14 | val | **test** |
| 10, 15 | test | **test** |

Every new piece should appear in at least one of piles 11-13 (so it's learned) and one of 14-15 (so it's tested).

---

## Step 1: Photos (you, with the LEGO)

- **30 single-type photos:** 6 per new piece, every copy in each photo, spread out, some flipped or on
  their side, 2-3 backgrounds, glass kept in the windows.
- **Piles 11-15:** 3 photos each, 10-20 pieces mixing new and old types, counts written down, touching pieces
  in 2 piles.

Send them in the project chat. Claude files them as `single_type/<type>/<type>_01.jpg` ... and
`my_piles/pile_011_1.jpg` ..., adds the counts to `counts.json`, and gives you two zips:
`single_type_photos_new.zip` and an updated `my_piles_photos.zip` (all 45 pile photos + counts).

## Step 2: Draw boxes on piles 11-15 (you, Label Studio, ~40 min)

1. `source ~/ls-env/bin/activate` then `label-studio start`. Open your `brickmatch-detect` project.
2. **Import** the 15 new `pile_011_1.jpg` ... `pile_015_3.jpg` photos. Your 30 old ones are still there.
3. Draw a `piece` box around every piece, same rules as `docs/box-labeling.md` Step 3. A window counts as
   one piece with its glass. Check each photo's box count against its counts.
4. **Export** "YOLO with Images" for the whole project, so all 45 photos are included.
5. Upload to your Drive `brickmatch` folder: the export as **`labels_export_45.zip`**, plus
   `single_type_photos_new.zip` and the new `my_piles_photos.zip` (replace the old one).

## Step 3: Colab setup (2 min)

Turn on the T4 GPU. Run Cell 2 of `docs/colab-setup.md` (clone + install). Then:

```python
from google.colab import drive; drive.mount('/content/drive')
import zipfile, shutil, pathlib
DRIVE = pathlib.Path('/content/drive/MyDrive/brickmatch')
for z, dest in [('labels_export_45.zip', '/content/ls_export'), ('my_piles_photos.zip', '/content/orig'),
                ('single_type_photos_new.zip', '/content/single_new'), ('crops_clean.zip', '/content/crops_unzip')]:
    shutil.rmtree(dest, ignore_errors=True); zipfile.ZipFile(DRIVE/z).extractall(dest)
print(len(list(pathlib.Path('/content/orig').rglob('pile_*.jpg'))), 'pile photos')   # expect 45
```

## Step 4: Retrain the detector (15 min)

**Why:** the detector only ever saw the first 8 shapes. An arch has a hole in it and a window is partly
see-through, so it may miss them or box half a piece. The classifier can only name what the detector finds.

```python
!cd /content/brickmatch && python train/split_detect.py --boxes /content/ls_export --photos /content/orig/my_piles
!cd /content/brickmatch && python train/train_detector.py --epochs 100
import glob, os
best = max(glob.glob('/content/brickmatch/runs/detector*/weights/best.pt'), key=os.path.getmtime)
shutil.copy(best, DRIVE/'detector_13types.pt'); print('saved', best)
```

The split should print `train 30 photos, val 9, test 6`. The last training line is
`test mAP@0.5 ... recall ...`. Send me that line. **Recall** is the share of pieces it found; it matters most,
because a missed piece can never be counted. Your old `detector_best.pt` stays as the "before" detector.

## Step 5: Crops of the new pieces (10 min)

Put your cleaned crops of the first 8 types in place, then let the new detector cut out the 5 new ones:

```python
train_dir = next(p for p in pathlib.Path('/content/crops_unzip').rglob('train') if (p/'brick_1x1').is_dir())
crops = pathlib.Path('/content/brickmatch/data/crops'); shutil.rmtree(crops, ignore_errors=True)
shutil.copytree(train_dir.parent, crops)
NEW = 'brick_2x3 slope45_2x4 slope_inv45_2x2 arch_1x4 window_1x2x2'
single = next(pathlib.Path('/content/single_new').rglob('arch_1x4')).parent
!cd /content/brickmatch && python train/cut_single_crops.py --photos {single} \
    --detector /content/drive/MyDrive/brickmatch/detector_13types.pt --types {NEW}
```

Expect about 20-80 train crops per type. The arch is lowest because you only have 4. Then **clean them by eye**
with Cell A and Cell B from `docs/real-crops.md` Step 3b, once for each of the 5 new types
(`piece = 'arch_1x4'` and so on). Delete anything that isn't one whole piece of that type. Save the result:

```python
shutil.make_archive(str(DRIVE/'crops_clean_13'), 'zip', '/content/brickmatch/data/crops')
```

From now on, `crops_clean_13.zip` is your single-type crop set.

## Step 6: Label the pile crops (60-90 min, saves as you go)

Cut every box out of all 45 pile photos. The old 8-type classifier suggests labels:

```python
!cd /content/brickmatch && python train/cut_pile_crops.py --boxes /content/ls_export \
    --photos /content/orig/my_piles --out /content/drive/MyDrive/brickmatch/pile_crops \
    --classifier /content/drive/MyDrive/brickmatch/runs/classifier_resnet18_1.0_pad_bal.pt
import sys; sys.path.insert(0, '/content/brickmatch/train')
import pile_labels as pl
pl.open('/content/drive/MyDrive/brickmatch/pile_crops')
```

Then for each pile 1 to 15: `pl.show(n)`, fix, `pl.done(n)`. How it works and what to watch for is in
`docs/pile-retraining.md` Step 3. If a Colab disconnect happens, just re-run the `import` and `pl.open` lines.

**The new pieces need you most.** The old model doesn't know them, so it can only guess a wrong type, and
those crops show up with red titles. Fix them with a short name or the full id, for example:

```python
pl.fix('pile_011_2', {4: 'arch', 9: 'win', 12: 'inv'})
```

Short names for the new pieces: `2x3` (brick_2x3), `s2x4` (slope45_2x4), `inv` (slope_inv45_2x2),
`arch` (arch_1x4), `win` (window_1x2x2). Telling them apart:
- **2x3 vs 2x2 / 2x4 brick:** count the studs along the long side.
- **Inverted slope vs 2x2 brick:** from above they look alike. Look for the angled face underneath or on the side.
- **Slope 2x4 vs slope 2x2:** the 2x4 is twice as wide, with 4 studs along the top row instead of 2.
- **Arch vs 1x4 brick:** the arch has a curved cut-out underneath.

Then add them to the training data:

```python
!cd /content/brickmatch && python train/add_pile_crops.py --pile-crops /content/drive/MyDrive/brickmatch/pile_crops
```

## Step 7: "Before" numbers (3 min)

The old models, on exactly the data the new ones will be tested on:

```python
OLD_DET, OLD_CLS = DRIVE/'detector_best.pt', DRIVE/'runs/classifier_resnet18_1.0_pad_bal.pt'
!cd /content/brickmatch && python train/eval_crops.py --classifier {OLD_CLS} --crops data/pile_test
!cd /content/brickmatch && python train/eval_piles.py --detector {OLD_DET} --classifier {OLD_CLS} | tail -3
```

The old classifier can't name the new types, so look at its **"on the 8 types this model knows"** line.
That's the fair comparison for the first 8. In the end-to-end lines, ignore `train`.

## Step 8: Train the 13-type classifier (10 min)

```python
!cd /content/brickmatch && python train/train_classifier.py --arch resnet18 --epochs 15 --pad --balance --tag 13types
!cp /content/brickmatch/runs/classifier_*13types* /content/drive/MyDrive/brickmatch/runs/
```

`--balance` matters more now: you have 4 arches but 120 1x2 bricks in the box, and without it the model would
learn that "probably not an arch" is a safe guess.

## Step 9: "After" numbers, and send them to me

```python
NEW_DET, NEW_CLS = DRIVE/'detector_13types.pt', DRIVE/'runs/classifier_resnet18_1.0_pad_bal_13types.pt'
!cd /content/brickmatch && python train/eval_crops.py --classifier {NEW_CLS} --crops data/pile_test
!cd /content/brickmatch && python train/eval_crops.py --classifier {NEW_CLS} --crops data/crops/test
!cd /content/brickmatch && python train/eval_piles.py --detector {NEW_DET} --classifier {NEW_CLS} | tail -3
```

| Held-out measure | Before | After |
|---|---|---|
| Pile crops, first 8 types | | |
| Pile crops, 5 new types | can't (0%) | |
| Single-type crops (13 types) | n/a | |
| End to end, val piles 7, 9, 14 | | |
| End to end, test piles 10, 15 | | |

**How to read it:**
- **First 8 on pile crops** should go up, because the new model trained on pile crops. If it drops, the new
  types are stealing from the old ones. The mix-ups list tells you which (2x3 vs 2x4 is the likely one).
- **New 5 on pile crops** is the new skill. It's tested on only a handful of pieces (piles 14-15), so read it
  per type, not as one number.
- **End to end** improves for two reasons at once: a better detector and a better classifier. Step 7 vs
  Step 9 measures both together. If you want to know which helped more, run `eval_piles.py` once more with
  `OLD_DET` and `NEW_CLS`.

If the "after" column is better, switch the demo to `detector_13types.pt` and
`classifier_resnet18_1.0_pad_bal_13types.pt` (`docs/demo.md`).
