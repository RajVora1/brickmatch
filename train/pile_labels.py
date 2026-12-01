"""Check and fix the piece type of every pile crop, in a Colab notebook.

    import sys; sys.path.insert(0, '/content/brickmatch/train')
    import pile_labels as pl
    pl.open('/content/drive/MyDrive/brickmatch/pile_crops')
    pl.show(1)                                  # every crop of pile 1, one row per photo
    pl.fix('pile_001_2', {3: 'p1x2', 5: '1x2'}) # crop 3 is really a plate 1x2, crop 5 a brick 1x2
    pl.done(1)                                  # pile 1 checked
    pl.status()                                 # which piles are left, and any count that doesn't add up

Every change is saved to labels.json straight away, so a Colab disconnect loses nothing.
"""
import json
import re
from collections import Counter
from pathlib import Path

import yaml

# The types the model knows: tier 1 in configs/pieces.yaml. Add a type there and it can be used here too.
_PIECES = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs/pieces.yaml").read_text())["pieces"]
TYPES = [p["id"] for p in _PIECES if p["tier"] == 1]
# Short names so fixes are quick to type. The full ids always work too.
ALIASES = {"1x1": "brick_1x1", "1x2": "brick_1x2", "1x4": "brick_1x4", "2x2": "brick_2x2", "2x4": "brick_2x4",
           "p1x2": "plate_1x2", "s2x1": "slope45_2x1", "s2x2": "slope45_2x2",
           "2x3": "brick_2x3", "s2x4": "slope45_2x4", "inv": "slope_inv45_2x2", "arch": "arch_1x4",
           "win": "window_1x2x2", "x": "not_a_piece"}
ALIASES = {k: v for k, v in ALIASES.items() if v in TYPES or v == "not_a_piece"}
SHORT = {v: k for k, v in ALIASES.items()}
NOT_A_PIECE = "not_a_piece"  # a box with no piece in it, or two pieces; left out of training

_root = None
_data = None
_truth = None


def open(folder):  # noqa: A001 - reads like a notebook command
    """folder: the --out folder of cut_pile_crops.py (it holds crops/, labels.json and a copy of counts.json)."""
    global _root, _data, _truth
    _root = Path(folder)
    _data = json.loads((_root / "labels.json").read_text())
    _truth = json.loads((_root / "counts.json").read_text())
    status()


def _save():
    (_root / "labels.json").write_text(json.dumps(_data, indent=1))


def _photos(pile):
    names = sorted({n[:10] for n in _data["crops"] if n.startswith(f"pile_{pile:03d}_")})
    return names


def _crops(photo):
    return sorted(n for n in _data["crops"] if n.startswith(photo + "_"))


def show(pile):
    """Every crop of one pile, one row per photo, with its current label. Red title = the model was unsure
    (under 60%) or the box had no counted piece left for it, so look at those first."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    photos = _photos(pile)
    if not photos:
        print(f"no crops for pile {pile}")
        return
    cols = max(len(_crops(p)) for p in photos)
    fig, axes = plt.subplots(len(photos), cols, figsize=(1.9 * cols, 2.3 * len(photos)), squeeze=False)
    for row, photo in zip(axes, photos):
        for ax in row:
            ax.axis("off")
        # Group by label so one odd-looking piece in a group stands out.
        crops = sorted(_crops(photo), key=lambda n: (_data["crops"][n]["piece"], n))
        for ax, name in zip(row, crops):
            c = _data["crops"][name]
            k = int(name[-6:-4])
            unsure = c.get("extra_box") or (0 < c.get("model_conf", 1) < 0.6)
            ax.imshow(Image.open(_root / "crops" / name))
            ax.set_title(f"{k}: {SHORT.get(c['piece'], c['piece'])}", fontsize=10,
                         color="red" if unsure and not c.get("fixed") else "black")
        row[0].set_title(f"{photo}\n" + row[0].get_title(), fontsize=10, color=row[0].title.get_color())
    plt.tight_layout()
    plt.show()
    for photo in photos:
        _check(photo, quiet=False)


def fix(photo, changes):
    """changes: {crop number: type}, e.g. {3: 'p1x2', 7: 'x'}. Types: a short name (1x1 1x2 1x4 2x2 2x4 p1x2
    s2x1 s2x2 2x3 s2x4 inv arch win), any tier-1 id from configs/pieces.yaml, or x for a box that isn't one whole piece."""
    for k, piece in changes.items():
        piece = ALIASES.get(piece, piece)
        if piece not in TYPES and piece != NOT_A_PIECE:
            raise ValueError(f"unknown type {piece!r}; use a short name ({', '.join(ALIASES)}) "
                             f"or a full id ({', '.join(TYPES)})")
        name = f"{photo}_{int(k):02d}.jpg"
        if name not in _data["crops"]:
            raise ValueError(f"no crop {name}")
        _data["crops"][name].update(piece=piece, fixed=True)
    _save()
    _check(photo, quiet=False)


def done(pile):
    """Mark a pile as checked by eye. Only checked piles go into training."""
    bad = [p for p in _photos(pile) if not _check(p, quiet=True)]
    if bad:
        print(f"not marked: {', '.join(bad)} don't add up to counts.json yet")
        return
    if pile not in _data["reviewed"]:
        _data["reviewed"].append(pile)
        _data["reviewed"].sort()
    _save()
    n_piles = len({n[5:8] for n in _data["crops"]})
    print(f"pile {pile} checked ({len(_data['reviewed'])}/{n_piles} done)")


def _check(photo, quiet):
    """True when this photo's labels add up to its row in counts.json."""
    got = Counter(c["piece"] for n, c in _data["crops"].items() if n.startswith(photo + "_") and c["piece"] in TYPES)
    want = Counter({t: n for t, n in _truth.get(f"{photo}.jpg", {}).items() if n})
    if got == want:
        if not quiet:
            print(f"{photo}: adds up")
        return True
    if not quiet:
        diff = ", ".join(f"{SHORT.get(t, t)} labeled {got[t]} but counted {want[t]}"
                         for t in sorted(set(got) | set(want)) if got[t] != want[t])
        print(f"{photo}: {diff}")
    return False


def status():
    piles = sorted({int(re.match(r"pile_(\d{3})", n).group(1)) for n in _data["crops"]})
    left = [p for p in piles if p not in _data["reviewed"]]
    print(f"{len(_data['crops'])} crops, piles checked: {_data['reviewed'] or 'none'}, left: {left or 'none'}")
    for p in piles:
        for photo in _photos(p):
            if not _check(photo, quiet=True):
                _check(photo, quiet=False)
