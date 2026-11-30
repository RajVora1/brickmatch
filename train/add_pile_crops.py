"""Put the checked pile crops next to the single-type crops, split BY PILE.

    python train/add_pile_crops.py --pile-crops /content/drive/MyDrive/brickmatch/pile_crops

    piles 2-6, 8, 11-13      -> data/crops/train/<type>/   the classifier learns from these
    pile 1                   -> data/crops/val/<type>/     picks the best epoch (one of every first-8 type)
    piles 7, 9, 10, 14, 15   -> data/pile_test/<type>/     never trained on: the before-vs-after test

The test piles are also the detector's val and test piles (train/split_detect.py), so train/eval_piles.py on
them stays fair for both the old and the new models. Crops labeled not_a_piece are skipped. Only piles marked done in
train/pile_labels.py are used, so a half-checked pile can't sneak in wrong labels.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = {1: "val", 7: "test", 9: "test", 10: "test", 14: "test", 15: "test"}  # the rest is train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pile-crops", required=True, help="the --out folder of cut_pile_crops.py")
    ap.add_argument("--crops", default=str(ROOT / "data/crops"), help="single-type crops (train/val/test)")
    ap.add_argument("--test-out", default=str(ROOT / "data/pile_test"))
    args = ap.parse_args()

    src = Path(args.pile_crops)
    data = json.loads((src / "labels.json").read_text())
    unchecked = sorted({int(re.match(r"pile_(\d{3})", n).group(1)) for n in data["crops"]} - set(data["reviewed"]))
    if unchecked:
        raise SystemExit(f"piles not checked yet: {unchecked}. Finish them with pile_labels.done(n) first.")

    crops, test_out = Path(args.crops), Path(args.test_out)
    if not (crops / "train").is_dir():
        raise SystemExit(f"{crops}/train is missing: unzip the single-type crops first")
    if any(crops.rglob("pile_*.jpg")):
        raise SystemExit(f"{crops} already has pile crops; re-unzip the single-type crops to start clean")
    shutil.rmtree(test_out, ignore_errors=True)

    n = {}
    for name, c in sorted(data["crops"].items()):
        if c["piece"] in ("?", "not_a_piece"):
            continue
        split = SPLIT.get(int(name[5:8]), "train")
        dest = (test_out if split == "test" else crops / split) / c["piece"]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "crops" / name, dest / name)
        n.setdefault(split, {}).setdefault(c["piece"], 0)
        n[split][c["piece"]] += 1
    for split in ("train", "val", "test"):
        row = n.get(split, {})
        print(f"{split:5s} +{sum(row.values()):3d} pile crops  " + "  ".join(f"{t} {k}" for t, k in sorted(row.items())))


if __name__ == "__main__":
    main()
