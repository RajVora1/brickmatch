"""The LDraw export writes one part line per placed piece, with one STEP per booklet step."""
from brickmatch.booklet import booklet_steps
from brickmatch.instructions import get_build
from brickmatch.ldraw import PART_FILE, to_ldr


def test_townhouse_export_has_every_piece_and_step():
    b = get_build("house_townhouse")
    text = to_ldr(b)
    parts = [line for line in text.splitlines() if line.startswith("1 ")]
    assert len(parts) == len(b["layout"])
    assert text.count("0 STEP") == len(booklet_steps(b))
    assert all(line.split()[-1] in PART_FILE.values() for line in parts)
