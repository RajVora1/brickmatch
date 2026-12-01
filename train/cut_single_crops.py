"""Cut every piece out of single-type photos with the detector. The folder name is the label.

    python train/cut_single_crops.py --photos /content/single/single_type --detector detector_best.pt \
        --types brick_2x3 slope45_2x4 slope_inv45_2x2 arch_1x4 window_1x2x2

Writes data/crops/{train,val,test}/<type>/<photo>_<k>.jpg. Photo _02 goes to val, _05 to test, the rest to
train (whole photos, never pieces of one photo split up). Only the --types you name are cut, so the crops you
already cleaned for other types are left alone. Same steps as docs/real-crops.md Step 2, as a script.
"""
import argparse
import re
import shutil
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True, help="folder with one subfolder per piece type")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/crops"))
    args = ap.parse_args()

    from ultralytics import YOLO  # noqa: PLC0415
    det = YOLO(args.detector)
    out = Path(args.out)
    for piece in args.types:
        files = sorted((Path(args.photos) / piece).glob("*.jpg"))
        if not files:
            print(f"{piece:16s} no photos found")
            continue
        for split in ("train", "val", "test"):
            shutil.rmtree(out / split / piece, ignore_errors=True)
            (out / split / piece).mkdir(parents=True)
        n = {"train": 0, "val": 0, "test": 0}
        for photo in files:
            i = int(re.search(r"_(\d+)\.jpg$", photo.name).group(1))
            split = "val" if i % 6 == 2 else "test" if i % 6 == 5 else "train"
            img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
            W, H = img.size
            boxes = det.predict(img, imgsz=1024, conf=0.5, max_det=100, verbose=False)[0].boxes.xyxy.tolist()
            # Drop boxes far smaller or bigger than this photo's typical box (single studs, cups, shadows).
            area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
            med = sorted(map(area, boxes))[len(boxes) // 2] if boxes else 0
            boxes = [b for b in boxes if 0.3 * med <= area(b) <= 3 * med]
            for k, (x1, y1, x2, y2) in enumerate(boxes):
                pad = 0.1 * max(x2 - x1, y2 - y1)  # same margin as the pipeline
                img.crop((max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))).save(
                    out / split / piece / f"{photo.stem}_{k:02d}.jpg", quality=95)
            n[split] += len(boxes)
        print(f"{piece:16s} {n}")


if __name__ == "__main__":
    main()
