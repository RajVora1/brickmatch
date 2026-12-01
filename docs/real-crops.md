# Train the classifier on your real pieces

**Goal:** use your detector to cut every piece out of your single-type photos. Each crop gets labeled automatically by its folder ("every piece in `brick_2x4/` photos is a 2x4"). Then you retrain the ResNet-18 classifier on those real crops instead of computer renders. This is where you find out how well it names *your* pieces in *your* photos.

**Time:** about 20 minutes, most of it waiting.

---

## Step 0: Upload the photos

Download **`single_type_photos.zip`** (attached in the chat, 83 MB) and upload it to your Google Drive `brickmatch` folder, next to the other two zips. Don't unzip it.

## Step 1: Save your detector to Drive (do this first)

Colab deletes everything in `/content` when the session ends, including the detector you just trained. Run this in the **same** session you trained in:

```python
# Save the trained detector to Drive so you never have to retrain it.
import glob, os, shutil
best = max(glob.glob('/content/brickmatch/runs/detector*/weights/best.pt'), key=os.path.getmtime)
shutil.copy(best, '/content/drive/MyDrive/brickmatch/detector_best.pt')
print('saved', best)
```

If it says `max() arg is an empty sequence`, the session restarted and the detector is gone. In that case, re-run the sorting cell and the training cell from `docs/box-labeling.md` Step 5 (about 5 minutes), then run this again.

## Step 2: Cut out the pieces

```python
# Run the detector on every single-type photo and save each box as a labeled crop.
import zipfile, shutil, pathlib, re, cv2
from ultralytics import YOLO

DRIVE = pathlib.Path('/content/drive/MyDrive/brickmatch')
src = pathlib.Path('/content/single'); shutil.rmtree(src, ignore_errors=True)
zipfile.ZipFile(DRIVE/'single_type_photos.zip').extractall(src)
crops = pathlib.Path('/content/brickmatch/data/crops')
shutil.rmtree(crops, ignore_errors=True)        # start clean: real crops only, no renders

det = YOLO(str(DRIVE/'detector_best.pt'))
counts = {}
for photo in sorted((src/'single_type').glob('*/*.jpg')):
    piece = photo.parent.name                    # the folder name is the label
    i = int(re.search(r'_(\d+)\.jpg$', photo.name).group(1))
    # Split whole photos, never pieces of one photo: _02 -> val, _05 -> test, the rest -> train.
    split = 'val' if i % 6 == 2 else 'test' if i % 6 == 5 else 'train'
    r = det.predict(str(photo), imgsz=1024, conf=0.5, max_det=100, verbose=False)[0]
    img = r.orig_img; H, W = img.shape[:2]
    out = crops/split/piece; out.mkdir(parents=True, exist_ok=True)
    # Drop boxes far smaller or bigger than this photo's typical box (single studs, cans, cups).
    boxes = r.boxes.xyxy.tolist()
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    med = sorted(map(area, boxes))[len(boxes) // 2] if boxes else 0
    boxes = [b for b in boxes if 0.3 * med <= area(b) <= 3 * med]
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        pad = 0.1 * max(x2 - x1, y2 - y1)        # keep a little background around the piece
        x1, y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        x2, y2 = min(W, int(x2 + pad)), min(H, int(y2 + pad))
        cv2.imwrite(str(out/f'{photo.stem}_{k:02d}.jpg'), img[y1:y2, x1:x2])
    c = counts.setdefault(piece, {'train': 0, 'val': 0, 'test': 0}); c[split] += len(boxes)
for piece, c in counts.items():
    print(f'{piece:14s} {c}')
```

It prints how many crops each type got. Expect roughly **train 40-50, val ~10, test ~10** per type, and about double for `brick_1x1`, which has 12 photos. If a type has far fewer than you'd expect from the photos, the detector is missing pieces there. Tell me which type.

## Step 3: Look at the crops (1 minute, don't skip)

```python
# Show 6 random training crops per type. Each row should be ONE piece type, one piece per image.
import random, matplotlib.pyplot as plt
dirs = sorted((crops/'train').iterdir())
fig, axes = plt.subplots(len(dirs), 6, figsize=(12, 2 * len(dirs)))
for row, d in zip(axes, dirs):
    files = sorted(d.glob('*.jpg')); random.shuffle(files)
    for ax in row: ax.axis('off')
    for ax, f in zip(row, files[:6]):
        ax.imshow(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
    row[0].set_title(d.name, loc='left', fontsize=10)
plt.tight_layout()
```

Each row should show single, whole pieces of that row's type. If you see crops of empty carpet, two pieces in one crop, or half a piece, clean them up with Step 3b.

## Step 3b: Delete the bad crops by hand

The detector only ever saw your piles, so on the single-type photos it sometimes boxes things that aren't pieces (a can lid, a cup, a patch of carpet) or a single stud. A wrong crop in the `brick_1x1` folder teaches the classifier "a can lid is a 1x1", so delete them.

**Cell A: show every crop of one type, numbered.**

```python
piece = 'brick_1x1'   # change this and re-run for each of the 8 types
files = sorted(crops.glob(f'*/{piece}/*.jpg'))
cols = 10; rows = -(-len(files) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(20, 2 * rows))
for ax in axes.flat: ax.axis('off')
for n, (ax, f) in enumerate(zip(axes.flat, files)):
    ax.imshow(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)); ax.set_title(n, fontsize=9)
plt.tight_layout(); plt.show()
print(len(files), 'crops')
```

**Cell B: delete the numbers that are wrong.**

```python
bad = [3, 17]         # the numbers above the bad crops
for n in set(bad): files[n].unlink(missing_ok=True)
print(len(bad), 'deleted')
```

Run Cell B **once** per type, then re-run Cell A to check (the numbers shift after deleting). Delete a crop if it isn't a piece, shows two pieces, or is cut off so much you couldn't tell the type yourself. Keep pieces that are just tilted or upside down; those are good practice for the model.

## Step 4: Train the classifier

```
!cd /content/brickmatch && python train/train_classifier.py --arch resnet18 --epochs 15
!mkdir -p /content/drive/MyDrive/brickmatch/runs && cp /content/brickmatch/runs/classifier_* /content/drive/MyDrive/brickmatch/runs/
```

It prints 15 `val acc` lines and then **`test acc on real crops: 0.xxx`**. Send me that last line. The second command saves the model and its confusion matrix (which pieces it mixes up) to Drive.

**What to expect:** lower than the 96% you got on renders. Something in the 70-95% range would be normal. The interesting part is *which* pieces it mixes up. 1x2 brick vs 1x2 plate, and the two slopes, are the likely ones. Also note that your 1x2/1x4/2x2/2x4 bricks are all yellow/orange/blue while the 1x1s are white/gray/red/purple. A high score could partly come from the model learning color instead of shape, which is worth a sentence in your log.
