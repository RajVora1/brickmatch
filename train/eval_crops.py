"""Score any classifier checkpoint on a folder of labeled crops (<folder>/<type>/*.jpg).

    python train/eval_crops.py --classifier runs/classifier_resnet18_1.0_pad_bal.pt --crops data/pile_test

Prints accuracy, accuracy per type, and every mix-up ("brick_1x4 -> brick_2x4: 5"). Use it to compare the old
and the new classifier on exactly the same crops.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brickmatch.pipeline import load_classifier  # noqa: E402


def score(classifier, folder):
    model, classes, tf = load_classifier(classifier)
    right, total, mixups = Counter(), Counter(), Counter()
    with torch.no_grad():
        for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
            for f in sorted(d.glob("*.jpg")):
                pred = classes[model(tf(Image.open(f).convert("RGB")).unsqueeze(0)).argmax(1).item()]
                total[d.name] += 1
                if pred == d.name:
                    right[d.name] += 1
                else:
                    mixups[(d.name, pred)] += 1
    return right, total, mixups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--crops", required=True)
    args = ap.parse_args()
    right, total, mixups = score(args.classifier, args.crops)
    n_right, n = sum(right.values()), sum(total.values())
    print(f"{Path(args.classifier).name} on {args.crops}: {n_right}/{n} right ({n_right / max(n, 1):.0%})")
    for t in sorted(total):
        print(f"  {t:12s} {right[t]:3d}/{total[t]:3d}")
    if mixups:
        print("mix-ups (true -> predicted):")
        for (t, p), k in mixups.most_common():
            print(f"  {t} -> {p}: {k}")


if __name__ == "__main__":
    main()
