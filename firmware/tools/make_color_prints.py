"""Color print sheets of the live-demo boards: real PKU photographs, not binary.

For every board in a ``boards.bin`` built from PKU crops (``make_boards.py
--dataset pku --names ...``), this cuts the matching 640x640 crop out of the
original color photograph -- resampled and shifted exactly as ``data/pku.py``
did when it made the training data -- and prints it with the four corner
squares the firmware aligns to (same geometry as ``make_prints.py``).

Each defective board gets two sheets: its defect-free TEMPLATE (from
``PCB_USED/``) and its TEST photo. In the demo you show the camera the template
first (``t``: it becomes the golden reference), then the test sheet (``c``).
A clean board prints only the template; use it as the test too.

Also written, for slides and for checking the result:

* ``key_board<N>.png``   the color test crop with the annotated defect boxes;
* ``full_board<N>.jpg``  the whole original photograph with the crop outlined.

Usage::

    python firmware/tools/make_color_prints.py \\
        --blob firmware/pcb_bench/models/pku_demo/boards.bin --out-dir live/prints/pku_demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_prints import BOARD_PX, DPI, FID_OFFSET, FID_SIZE, LETTER_IN, read_blob  # noqa: E402
from pku import CLASS_NAMES, board_scale, read_voc, resample, shift_image  # noqa: E402

CLASS_DIRS = {"missing_hole": "Missing_hole", "mouse_bite": "Mouse_bite",
              "open_circuit": "Open_circuit", "short": "Short", "spur": "Spur",
              "spurious_copper": "Spurious_copper"}


def find_row(rows: list[dict], name: str) -> dict:
    base = name[:-1] if name.endswith("c") and not name[-1].isdigit() else name
    hits = [r for r in rows if r["stem"].split("/")[-1].startswith(base)]
    if len(hits) != 1:
        raise SystemExit(f"{name}: {len(hits)} matching crops in the index "
                         "(names longer than 15 characters are cut in boards.bin; "
                         "pass --names with the full names)")
    return hits[0]


def color_crops(root: Path, row: dict):
    board = row["board"]
    stem = row["source"].rsplit(".", 1)[0]
    kind = stem.split("_", 1)[1].rsplit("_", 1)[0]
    photo = root / "images" / CLASS_DIRS[kind] / row["source"]
    template = root / "PCB_USED" / f"{board}.JPG"
    scale = board_scale(board)
    x0, y0 = row["crop"]
    dx, dy = row["shift"]
    with Image.open(photo) as im:
        full = im.convert("RGB")
    with Image.open(template) as im:
        temp = np.asarray(im.convert("RGB"), dtype=np.uint8)
    test = shift_image(resample(np.asarray(full, dtype=np.uint8), scale), dx, dy)
    temp = resample(temp, scale)
    sl = (slice(y0, y0 + BOARD_PX), slice(x0, x0 + BOARD_PX))
    _, boxes = read_voc(root / "Annotations" / CLASS_DIRS[kind] / f"{stem}.xml")
    return test[sl], temp[sl], full, boxes, scale, (x0, y0), (dx, dy)


def render_color(board_rgb: np.ndarray, scale: float) -> np.ndarray:
    """RGB image of the board photo plus the four black corner squares."""
    margin = FID_OFFSET + FID_SIZE
    side = BOARD_PX + 2 * margin
    size = int(round(side * scale))
    img = Image.new("RGB", (size, size), (255, 255, 255))
    b = Image.fromarray(board_rgb).resize(
        (int(round(BOARD_PX * scale)),) * 2, Image.LANCZOS)
    img.paste(b, (int(round(margin * scale)),) * 2)
    draw = ImageDraw.Draw(img)
    for cx in (-FID_OFFSET, BOARD_PX + FID_OFFSET):
        for cy in (-FID_OFFSET, BOARD_PX + FID_OFFSET):
            x0 = int(round((cx - FID_SIZE / 2 + margin) * scale))
            x1 = int(round((cx + FID_SIZE / 2 + margin) * scale))
            y0 = int(round((cy - FID_SIZE / 2 + margin) * scale))
            y1 = int(round((cy + FID_SIZE / 2 + margin) * scale))
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(0, 0, 0))
    return np.asarray(img)


def make_pdf(sheets, board_mm: float, out: Path) -> None:
    dots_per_mm = DPI / 25.4
    scale = board_mm * dots_per_mm / BOARD_PX
    page_w, page_h = int(LETTER_IN[0] * DPI), int(LETTER_IN[1] * DPI)
    try:
        font = ImageFont.truetype("arial.ttf", int(3.2 * dots_per_mm))
    except OSError:
        font = ImageFont.load_default()
    pages = []
    centres_mm = (75.0, 205.0)   # two sheets per page, only one in view at a time
    for p in range(0, len(sheets), 2):
        page = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        draw = ImageDraw.Draw(page)
        for slot, (label, rgb) in enumerate(sheets[p:p + 2]):
            pattern = render_color(rgb, scale)
            ph = pattern.shape[0]
            cx = page_w // 2
            cy = int(centres_mm[slot] * dots_per_mm)
            page.paste(Image.fromarray(pattern), (cx - ph // 2, cy - ph // 2))
            ty = cy - ph // 2 - int(22 * dots_per_mm)
            tw = draw.textlength(label, font=font)
            draw.text((cx - tw / 2, ty), label, fill=(0, 0, 0), font=font)
        pages.append(page)
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blob", default="firmware/pcb_bench/models/pku_demo/boards.bin")
    ap.add_argument("--names", default=None,
                    help="full crop names in blob order, if they were cut in the blob")
    ap.add_argument("--root", default="data/PKU-DATASET")
    ap.add_argument("--index", default="data/PKU-crops/index.json")
    ap.add_argument("--out-dir", default="live/prints/pku_demo")
    ap.add_argument("--sizes-mm", default="42,30")
    args = ap.parse_args()

    boards = read_blob(Path(args.blob))
    idx = json.loads(Path(args.index).read_text())
    rows = idx["rows"] if "rows" in idx else idx[[k for k in idx if k != "meta"][0]]
    full_names = args.names.split(",") if args.names else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)

    sheets = []
    for k, (index, name, is_clean, n_def, _) in enumerate(boards):
        full_name = full_names[k] if full_names and k < len(full_names) else name
        row = find_row(rows, full_name)
        test, temp, full, boxes, scale, (x0, y0), (dx, dy) = color_crops(root, row)
        if is_clean:
            sheets.append((f"Board {index} TEMPLATE (clean)  -  board {row['board']}  "
                           f"-  t, then c on this same sheet", temp))
            continue
        local = [(round(a * scale) - dx - x0, round(b * scale) - dy - y0,
                  round(c * scale) - dx - x0, round(d * scale) - dy - y0, cls)
                 for a, b, c, d, cls in boxes]
        local = [bx for bx in local
                 if bx[2] > 0 and bx[3] > 0 and bx[0] < BOARD_PX and bx[1] < BOARD_PX]
        kinds = sorted({CLASS_NAMES[c] for *_, c in local})
        sheets.append((f"Board {index} TEMPLATE  -  board {row['board']}  -  show first, "
                       f"type {index} then t", temp))
        sheets.append((f"Board {index} TEST  -  {', '.join(kinds)}  -  then type c", test))

        key = Image.fromarray(test)
        draw = ImageDraw.Draw(key)
        for a, b, c, d, cls in local:
            draw.rectangle([a - 4, b - 4, c + 4, d + 4], outline=(255, 0, 0), width=3)
            draw.text((a, max(0, b - 16)), CLASS_NAMES[cls], fill=(255, 0, 0))
        key.save(out_dir / f"key_board{index}.png")

        f = full.copy()
        draw = ImageDraw.Draw(f)
        draw.rectangle([(x0 + dx) / scale, (y0 + dy) / scale,
                        (x0 + dx + BOARD_PX) / scale, (y0 + dy + BOARD_PX) / scale],
                       outline=(255, 255, 0), width=12)
        for a, b, c, d, _ in boxes:
            draw.rectangle([a, b, c, d], outline=(255, 0, 0), width=10)
        f.thumbnail((1600, 1600))
        f.save(out_dir / f"full_board{index}.jpg", quality=90)
        print(f"  board {index}: {full_name}  {', '.join(kinds)}")

    for mm in (float(s) for s in args.sizes_mm.split(",")):
        out = out_dir / f"pcb_color_prints_{mm:g}mm.pdf"
        make_pdf(sheets, mm, out)
        print(f"wrote {out}: {len(sheets)} sheets")


if __name__ == "__main__":
    main()
