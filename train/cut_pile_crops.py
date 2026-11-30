"""Cut every hand-drawn box out of the 30 pile photos and suggest a piece type for each crop.

The classifier so far only saw single-type photos (one kind of piece, spread out). In a mixed pile the pieces
lie at other angles, next to other types, on other backgrounds, so it mixes up shapes there. This script turns
the boxes you already drew in Label Studio into classifier training crops, so it can learn from real piles.

    python train/cut_pile_crops.py --boxes /content/ls_export --photos /content/orig/my_piles \
        --out /content/drive/MyDrive/brickmatch/pile_crops \
        --classifier /content/drive/MyDrive/brickmatch/runs/classifier_resnet18_1.0_pad_bal.pt

Writes <out>/crops/pile_NNN_K_BB.jpg and <out>/labels.json. With --classifier, each crop gets a suggested
type. The suggestions per photo are forced to add up to that photo's counts in counts.json (if the photo has
two 1x4s, exactly two crops are suggested as 1x4: the two the model finds most 1x4-like). You then check every
suggestion by eye with train/pile_labels.py. Without --classifier every crop starts as "?".
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

MARGIN = 0.1  # same margin as the pipeline's crops (brickmatch/pipeline.py) and the single-type crops
PHOTO = re.compile(r"pile_(\d{3})_(\d)")


def read_boxes(label_file, W, H):
    """YOLO lines 'class xc yc w h' (0-1 fractions of the photo) -> pixel boxes (x1, y1, x2, y2)."""
    boxes = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        xc, yc, w, h = (float(v) for v in parts[1:])
        boxes.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    # Top-to-bottom, left-to-right, so crop numbers roughly follow the photo.
    return sorted(boxes, key=lambda b: (round(b[1] / (H / 8)), b[0]))


def cut(img, box):
    x1, y1, x2, y2 = box
    pad = MARGIN * max(x2 - x1, y2 - y1)
    W, H = img.size
    return img.crop((max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)))


def assign(probs, counts, classes):
    """Best labels for one photo's crops, given how many of each type the photo really has.

    probs: one row of class probabilities per crop. Each piece in counts becomes one "slot"; the Hungarian
    algorithm gives each crop a slot so the total -log(probability) is lowest. Crops left over (more boxes than
    counted pieces) keep the model's top guess, and are flagged so you look twice.
    """
    import numpy as np  # noqa: PLC0415
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    slots = [t for t, n in sorted(counts.items()) for _ in range(n) if t in classes]
    cost = -np.log(np.asarray(probs)[:, [classes.index(t) for t in slots]] + 1e-9)
    rows, cols = linear_sum_assignment(cost)
    labels = [classes[int(np.argmax(p))] for p in probs]
    forced = set()
    for r, c in zip(rows, cols):
        labels[r] = slots[c]
        forced.add(r)
    return labels, [i not in forced for i in range(len(probs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True, help="Label Studio YOLO export (any folder layout)")
    ap.add_argument("--photos", required=True, help="folder with pile_001_1.jpg ... and counts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classifier", help="checkpoint used to suggest a type for each crop")
    args = ap.parse_args()

    photos, out = Path(args.photos), Path(args.out)
    truth = json.loads((photos / "counts.json").read_text())
    (out / "crops").mkdir(parents=True, exist_ok=True)
    labels_path = out / "labels.json"
    if labels_path.exists():
        raise SystemExit(f"{labels_path} already exists. It may hold your checked labels; move it away first.")

    model = None
    if args.classifier:
        import sys  # noqa: PLC0415

        import torch  # noqa: PLC0415
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from brickmatch.pipeline import load_classifier  # noqa: PLC0415
        model, classes, tf = load_classifier(args.classifier)

    label_files = {}
    for f in Path(args.boxes).rglob("*.txt"):
        m = PHOTO.search(f.name)
        if m:
            label_files[m.group(0)] = f
    if not label_files:
        raise SystemExit(f"no pile_NNN_K box files under {args.boxes}")

    crops, problems = {}, []
    for photo in sorted(label_files):
        img = ImageOps.exif_transpose(Image.open(photos / f"{photo}.jpg")).convert("RGB")
        boxes = read_boxes(label_files[photo], *img.size)
        want = truth.get(f"{photo}.jpg", {})
        if len(boxes) != sum(want.values()):
            problems.append(f"{photo}: {len(boxes)} boxes but counts.json says {sum(want.values())} pieces")
        names, probs = [], []
        for k, box in enumerate(boxes):
            name = f"{photo}_{k:02d}.jpg"
            crop = cut(img, box)
            crop.save(out / "crops" / name, quality=95)
            names.append(name)
            if model is not None:
                with torch.no_grad():
                    probs.append(model(tf(crop).unsqueeze(0)).softmax(1)[0].tolist())
        if model is not None and names:
            suggested, leftover = assign(probs, want, classes)
        else:
            suggested, leftover = ["?"] * len(names), [False] * len(names)
        for i, name in enumerate(names):
            conf = probs[i][classes.index(suggested[i])] if probs else 0.0
            crops[name] = {"piece": suggested[i], "model_conf": round(conf, 3), "extra_box": leftover[i]}

    labels_path.write_text(json.dumps({"crops": crops, "reviewed": []}, indent=1))
    (out / "counts.json").write_text(json.dumps(truth, indent=1))  # pile_labels.py checks labels against it
    print(f"{len(crops)} crops from {len(label_files)} photos -> {out}")
    for p in problems:
        print("CHECK:", p)


if __name__ == "__main__":
    main()
