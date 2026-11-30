"""Copy the Label Studio box export into data/detect/{train,val,test}, split BY PILE.

    python train/split_detect.py --boxes /content/ls_export --photos /content/orig/my_piles

    train: piles 1-6, 8, 11-13     val: piles 7, 9, 14     test: piles 10, 15

All 3 photos of a pile stay together, so the detector is never tested on a pile it saw from another angle.
Uses the original photos, not Label Studio's renamed copies. Replaces the old Colab cell in
docs/box-labeling.md Step 5 and gives the same split for piles 1-10.
"""
import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = {7: "val", 9: "val", 14: "val", 10: "test", 15: "test"}  # the rest is train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True, help="Label Studio YOLO export (any folder layout)")
    ap.add_argument("--photos", required=True, help="folder with pile_001_1.jpg ...")
    ap.add_argument("--out", default=str(ROOT / "data/detect"))
    args = ap.parse_args()

    out, photos = Path(args.out), Path(args.photos)
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            d = out / sub / split
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
    stats, missing = {}, []
    for lab in sorted(Path(args.boxes).rglob("*.txt")):
        m = re.search(r"pile_(\d{3})_(\d)", lab.name)
        if not m:
            continue  # classes.txt
        name, split = m.group(0), SPLIT.get(int(m.group(1)), "train")
        img = photos / f"{name}.jpg"
        if not img.exists():
            missing.append(name)
            continue
        shutil.copy(img, out / "images" / split / f"{name}.jpg")
        shutil.copy(lab, out / "labels" / split / f"{name}.txt")
        s = stats.setdefault(split, [0, 0])
        s[0] += 1
        s[1] += sum(1 for line in lab.read_text().splitlines() if line.strip())
    for split in ("train", "val", "test"):
        photos_n, boxes = stats.get(split, [0, 0])
        print(f"{split:5s} {photos_n:2d} photos, {boxes:3d} boxes")
    if missing:
        print("no photo for:", ", ".join(missing))


if __name__ == "__main__":
    main()
