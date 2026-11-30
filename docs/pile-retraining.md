# Retrain the classifier on pile crops (step by step)

> **Training on all 13 types (with the 5 newer pieces)?** Follow `docs/new-pieces-training.md`. It uses the
> same tools, and Step 3 below explains the label check it relies on.

**Why:** the classifier learned only from single-type photos: one kind of piece, spread out, on one
background. On mixed piles it mixes up shapes (1x4 called 2x4, brick 1x2 called plate 1x2, 1x2 and slope 2x1
called 1x1). That's the **domain gap**: the training photos don't look like the photos you actually care
about. The fix is to show it crops from real piles. You already drew a box around every piece in all 30 pile
photos for the detector, so the crops are free. What's missing is the **type** of each crop, which you add here.

**The experiment:** same detector, same held-out piles (7, 9, 10), old classifier vs new classifier. The only
thing that changes is the training data, so any difference comes from the pile crops.

| Piles | What they're used for | Why |
|---|---|---|
| 2, 3, 4, 5, 6, 8 | classifier **train** | the most pieces (63 pieces, 189 crops) |
| 1 | classifier **val** (picks the best epoch) | has exactly one of every type |
| 7, 9, 10 | **test**, never trained on | also the detector's val/test piles, so the end-to-end check stays fair |

All 3 photos of one pile stay in the same split. Same pieces from another angle would leak the answer.

**Time:** about 1 to 1.5 hours. Most of it is Step 3 (checking labels), which saves as you go.

---

## Step 0: Check your Drive (1 min)

Open a Colab notebook with the T4 GPU on (Runtime > Change runtime type). Run Cell 2 of `docs/colab-setup.md`
(secrets, clone, install), then:

```python
# Until the PR is merged, use its branch. After merging, skip these two lines.
!git fetch -q origin claude/project-thread-b4y2yj && git checkout -q FETCH_HEAD
!ls train/   # should list cut_pile_crops.py, pile_labels.py, add_pile_crops.py, eval_crops.py

from google.colab import drive; drive.mount('/content/drive')
!ls /content/drive/MyDrive/brickmatch /content/drive/MyDrive/brickmatch/runs
```

You need these 5 files from earlier weeks. If one is missing, stop and tell me which.

- `labels_export.zip`: your Label Studio boxes
- `my_piles_photos.zip`: the 30 pile photos + `counts.json`
- `crops_clean.zip`: the hand-cleaned single-type crops
- `detector_best.pt`: the detector
- `runs/classifier_resnet18_1.0_pad_bal.pt`: the current classifier (the "before" model)

## Step 1: Unzip everything (1 min)

```python
import zipfile, shutil, pathlib
DRIVE = pathlib.Path('/content/drive/MyDrive/brickmatch')
for z, dest in [('labels_export.zip', '/content/ls_export'), ('my_piles_photos.zip', '/content/orig'),
                ('crops_clean.zip', '/content/crops_unzip')]:
    shutil.rmtree(dest, ignore_errors=True); zipfile.ZipFile(DRIVE/z).extractall(dest)

# Put the single-type crops at data/crops/{train,val,test}, wherever they sit inside the zip.
train_dir = next(p for p in pathlib.Path('/content/crops_unzip').rglob('train') if (p/'brick_1x1').is_dir())
crops = pathlib.Path('/content/brickmatch/data/crops'); shutil.rmtree(crops, ignore_errors=True)
shutil.copytree(train_dir.parent, crops)
for s in ('train', 'val', 'test'):
    print(s, sum(1 for _ in (crops/s).rglob('*.jpg')), 'single-type crops')
```

Expect roughly 550 crops in total, most of them in train.

## Step 2: Cut out the pile crops with suggested labels (2 min)

```python
!cd /content/brickmatch && python train/cut_pile_crops.py --boxes /content/ls_export \
    --photos /content/orig/my_piles --out /content/drive/MyDrive/brickmatch/pile_crops \
    --classifier /content/drive/MyDrive/brickmatch/runs/classifier_resnet18_1.0_pad_bal.pt
```

It should print `340 crops from 30 photos` (113 pieces x 3 photos, a few more or less if a box count
differs from `counts.json`; it prints a `CHECK:` line for those).

**What it does:** for every box you drew, it cuts the piece out with the same 10% margin the pipeline uses, and
saves it to Drive (so a Colab disconnect loses nothing). Then the current classifier **suggests** a type for
each crop. You know from `counts.json` that, say, photo `pile_003_1` has two 2x4s, so it gives the 2x4 label to
exactly the two crops that look most 2x4-like. This is called **model-assisted labeling**: you correct the
model instead of typing all 340 labels from scratch. Most suggestions will be right; your job is the ones that
aren't.

## Step 3: Check every label by eye (40-60 min, the important part)

Run this once:

```python
import sys; sys.path.insert(0, '/content/brickmatch/train')
import pile_labels as pl
pl.open('/content/drive/MyDrive/brickmatch/pile_crops')
```

Then for each pile, 1 to 10:

```python
pl.show(1)
```

You see one row per photo, crops grouped by their label. The title is `crop number: type`. **Red titles** are
the ones the model was unsure about; look at those first. Under the pictures, each photo says either
`adds up` or what doesn't match `counts.json`.

If a label is wrong, fix it with the photo name and the crop number:

```python
pl.fix('pile_001_2', {3: 'p1x2', 5: '1x2'})
```

Short names: `1x1 1x2 1x4 2x2 2x4` (bricks), `p1x2` (plate), `s2x1 s2x2` (slopes), and `x` for a box that
isn't one whole piece (empty, or two pieces). `x` crops are left out of training.

When every crop in the pile is right, mark it:

```python
pl.done(1)
```

`done` refuses if a photo's labels don't add up to `counts.json`. Run `pl.status()` any time to see which
piles are left.

**How to tell the confusing ones apart**
- **Brick 1x2 vs plate 1x2:** a plate is a third as tall. Seen from the side it's a thin strip.
- **Brick 1x2 vs slope 2x1:** the slope has one stud and a slanted face where the second stud would be.
- **1x4 vs 2x4:** count the rows of studs. One row = 1x4.
- **2x2 brick vs slope 2x2:** the slope has only one row of studs and a slanted face.
- **1x1 vs 1x2 seen end-on:** look for the second stud, or how long the side wall is.

**Why this matters more than anything else in this guide:** the model can only be as right as its labels. And
`adds up` is not proof: if a 1x2 brick and a 1x2 plate in the same photo got swapped, the counts still add
up. Two traps to avoid:
- **Don't trust the suggestion because it's there.** That's *automation bias*, and it would teach the new
  model the old model's mistakes. Look at the piece, not the title.
- **Piles 7, 9 and 10 need the same care.** They're the test set, and a wrong test label makes the score
  wrong in either direction.

## Step 4: Add the pile crops to the training data (1 min)

```python
!cd /content/brickmatch && python train/add_pile_crops.py --pile-crops /content/drive/MyDrive/brickmatch/pile_crops
```

It prints how many crops of each type went to train, val and test. Expect about `train +189`, `val +24`,
`test +126`. The test crops go to a separate folder, `data/pile_test`, so the single-type test set stays
unchanged and you can check the new model didn't get *worse* on it.

## Step 5: Measure the "before" (3 min)

Run the old classifier on the held-out piles before training anything, in this same session, so both runs use
exactly the same data and code.

```python
OLD = '/content/drive/MyDrive/brickmatch/runs/classifier_resnet18_1.0_pad_bal.pt'
DET = '/content/drive/MyDrive/brickmatch/detector_best.pt'
!cd /content/brickmatch && python train/eval_crops.py --classifier {OLD} --crops data/pile_test
!cd /content/brickmatch && python train/eval_crops.py --classifier {OLD} --crops data/crops/test
!cd /content/brickmatch && python train/eval_piles.py --detector {DET} --classifier {OLD} | tail -3
```

Three numbers to write down:
1. **Pile crops** (first command): how often it names a hand-boxed pile piece right. This isolates the
   classifier, because the boxes are yours, not the detector's. The `mix-ups` list shows which shapes it confuses.
2. **Single-type crops** (second): the score from week 4, about 96%.
3. **End to end** (third): the `val` and `test` lines (ignore `train`: the detector trained on those piles), "pieces right X/Y". The detector finds the pieces and the
   classifier names them, compared with `counts.json`. Last time: val 51/72 (71%), test 46/54 (85%).

## Step 6: Train the new classifier (5-10 min)

```python
!cd /content/brickmatch && python train/train_classifier.py --arch resnet18 --epochs 15 --pad --balance --tag piles
!cp /content/brickmatch/runs/classifier_*_piles* /content/drive/MyDrive/brickmatch/runs/
```

Same settings as the old model. Only the data is different, so it's a fair comparison. `--tag piles` gives it a
new name (`classifier_resnet18_1.0_pad_bal_piles.pt`), so the old model in Drive isn't overwritten.

## Step 7: Measure the "after" (3 min)

```python
NEW = '/content/drive/MyDrive/brickmatch/runs/classifier_resnet18_1.0_pad_bal_piles.pt'
!cd /content/brickmatch && python train/eval_crops.py --classifier {NEW} --crops data/pile_test
!cd /content/brickmatch && python train/eval_crops.py --classifier {NEW} --crops data/crops/test
!cd /content/brickmatch && python train/eval_piles.py --detector {DET} --classifier {NEW} | tail -3
```

Fill in the table (it's ready for your progress log) and send it to me:

| Held-out measure | Before | After |
|---|---|---|
| Pile crops right (piles 7, 9, 10) | | |
| Single-type crops right | | |
| End to end, val piles 7, 9 | | |
| End to end, test pile 10 | | |

**How to read it:**
- **Pile crops** should go up. That's the point of this whole exercise.
- **Single-type** should stay about the same. If it drops a lot, the model traded one kind of photo for the other.
- **End to end** is what a user feels. It can't beat the detector: if the detector misses a piece, no
  classifier can name it.
- **Small test, so be careful with small differences.** 126 crops are really only 42 pieces seen 3 times. A
  change of 2 or 3 pieces could be luck. A clear jump, or one mix-up from the before list vanishing, is real.

## Step 8 (optional): use the new model in the demo

In `docs/demo.md`, swap `classifier_resnet18_1.0_pad_bal.pt` for `classifier_resnet18_1.0_pad_bal_piles.pt`.
Only do this if the "after" column is better.
