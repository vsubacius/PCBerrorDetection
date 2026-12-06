"""Full-board comparison: print sheets and the firmware blob for one whole PKU board.

The ablation sheets (``make_color_prints.py``) each hold one 640x640 cut-out
of a board. This tool prints WHOLE boards instead -- PKU boards 06 and 11,
both from the test fold (never trained on) -- each as its defect-free template
and six defective photos, one per defect class, and writes ``fullboard.bin``,
which the ``pku_full`` firmware build embeds.

How a full board is checked (firmware/pcb_bench/FULL_BOARD.md):

* The board is resampled to 22.4 px/mm (the training scale) and padded so it
  splits into regions of 640 x 640 whose origins are all multiples of 120.
  Board 06: 2920 x 2320 px, 20 regions at x = 0, 600, 1200, 1800, 2280 and
  y = 0, 600, 1200, 1680. Board 11: 1360 x 1360 px, 9 regions. The tiles of
  all regions lie on ONE global 160/120 tile grid, so a tile shared by two
  regions is the same tile in both.
* The phone page finds the four corner squares of the sheet, maps the photo
  to board pixels and sends each region (template | test, side by side) to
  the chip. The chip runs the same colour rule, shift search, gate and int8
  models as for a single 640 sheet, and scores the region with the labels
  stored here.

Blob layout (little-endian), mirrored by ``main/fullboard.hpp``::

    One block per board, back to back. Each block:
    header (64 B): "PCBF", u32 version, u32 width, u32 height (padded board),
                   u32 n_regions, u32 n_tests, u32 photo_w, u32 photo_h,
                   f32 fid_size, f32 fid_offset, f32 mark_size, f32 mark_dx,
                   char board[4], u32 block_bytes (header included), pad
    regions (256 B): n_regions x (u16 x0, u16 y0), zero padded (max 64)
    tests: n_tests x 512 B: char name[32], u32 n_boxes,
                   then n <= 39 boxes {u16 x1, y1, x2, y2; u8 channel; u8 pad[3]}
    metas: n_tests x n_regions x 512 B, the same layout as boards.bin's board
                   meta (main/boards.hpp BlobBoardMeta); in each defect entry
                   pad[0] is the box's index in its test, so the phone can
                   count a defect once even when two regions both find it
    template: height rows of width/8 bytes, MSB first, 1 = no copper

Usage::

    python firmware/tools/make_fullboard.py --root data/PKU-DATASET
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[2]
for sub in ("data", "eval"):
    sys.path.insert(0, str(_REPO / sub))

from binarize import binarize_board  # noqa: E402
from pku import CLASS_NAMES, board_scale, best_shift, read_voc, resample, shift_image  # noqa: E402
from tiling import TileGrid, label_tiles  # noqa: E402
from metrics import qualifying_tiles  # noqa: E402

#: Both boards are in the PKU TEST fold (data/pku.py DEFAULT_TEST_BOARDS): no
#: photo of either was used for training or for picking thresholds.
#: Board 06: one test photo per defect class, the same photos the 640 ablation
#: boards were cut from (models/pku_ablation/names.txt). Board 11: photographed
#: at 40.6 px/mm and resampled to 22.4 (a different capture scale), photo 01
#: of each class.
BOARDS = {
    "06": ["06_open_circuit_02", "06_short_10", "06_mouse_bite_01", "06_spur_07",
           "06_spurious_copper_10", "06_missing_hole_09"],
    "11": ["11_open_circuit_01", "11_short_01", "11_mouse_bite_01", "11_spur_01",
           "11_spurious_copper_01", "11_missing_hole_01"],
}
CLASS_DIRS = {"missing_hole": "Missing_hole", "mouse_bite": "Mouse_bite",
              "open_circuit": "Open_circuit", "short": "Short", "spur": "Spur",
              "spurious_copper": "Spurious_copper"}

REGION = 640
STRIDE = 600            # multiple of the 120 px tile stride
#: Corner squares of the full sheet, in board pixels (the page reads them
#: from the blob, so only this file sets them).
FID_SIZE = 120.0
FID_OFFSET = 130.0      # centre is this far outside each board corner, in x and in y
MARK_SIZE = 60.0        # small square right of the top-left corner square:
MARK_DX = 160.0         # tells the page which corner is top-left

MAGIC = b"PCBF"
VERSION = 1
MAX_REGIONS = 64
MAX_BOXES = 39
META_BYTES = 512
MAX_DEFECTS = 48

PAGES = {   # name: (width_in, height_in, dpi), landscape
    "letter": (11.0, 8.5, 450),
    "tabloid": (17.0, 11.0, 300),
}


def padded(length: int) -> int:
    """Smallest length >= `length` whose last region starts on the 120 px grid."""
    return REGION + -(-(length - REGION) // 120) * 120


def origins(length: int) -> list[int]:
    xs = list(range(0, length - REGION + 1, STRIDE))
    if xs[-1] + REGION < length:
        xs.append(length - REGION)
    assert all(x % 120 == 0 for x in xs), xs
    return xs


def class_mask(row) -> int:
    return int(sum(1 << c for c in range(6) if row[c]))


def load_pair(root: Path, board: str):
    with Image.open(root / "PCB_USED" / f"{board}.JPG") as im:
        temp_rgb = resample(np.asarray(im.convert("RGB"), dtype=np.uint8), board_scale(board))
    temp_mask, thr = binarize_board(temp_rgb)
    tests = []
    for name in BOARDS[board]:
        kind = name.split("_", 1)[1].rsplit("_", 1)[0]
        with Image.open(root / "images" / CLASS_DIRS[kind] / f"{name}.jpg") as im:
            rgb = resample(np.asarray(im.convert("RGB"), dtype=np.uint8), board_scale(board))
        mask, _ = binarize_board(rgb, thresholds=thr)
        dx, dy = best_shift(mask, temp_mask)
        rgb = shift_image(rgb, dx, dy)
        _, raw = read_voc(root / "Annotations" / CLASS_DIRS[kind] / f"{name}.xml")
        s = board_scale(board)
        boxes = np.array([[round(a * s) - dx, round(b * s) - dy, round(c * s) - dx,
                           round(d * s) - dy, k] for a, b, c, d, k in raw], dtype=np.int32)
        tests.append((name, kind, rgb, boxes, (dx, dy)))
    return temp_rgb, temp_mask, thr, tests


def pad_to(rgb: np.ndarray, fill) -> np.ndarray:
    out = np.empty((padded(rgb.shape[0]), padded(rgb.shape[1]), 3), np.uint8)
    out[:] = np.asarray(fill, np.uint8)
    out[:rgb.shape[0], :rgb.shape[1]] = rgb
    return out


def region_meta(boxes: np.ndarray, x0: int, y0: int, grid: TileGrid) -> bytes:
    local = boxes.copy()
    local[:, [0, 2]] -= x0
    local[:, [1, 3]] -= y0
    y, ignore = label_tiles(local, grid)
    qual = qualifying_tiles(local, grid)
    entries = [(i, b, q) for i, (b, q) in enumerate(zip(local, qual)) if len(q)]
    assert len(entries) <= MAX_DEFECTS
    meta = f"r{x0 // 120:02d}{y0 // 120:02d}".encode().ljust(16, b"\0")
    meta += struct.pack("<II", 0, len(entries))
    meta += bytes(class_mask(y[t] > 0) for t in range(25))
    meta += bytes(class_mask(ignore[t]) for t in range(25))
    meta += bytes(25) + b"\0"
    for i, b, q in entries:
        meta += struct.pack("<BB2xI", int(b[4]) - 1, i, int(sum(1 << int(t) for t in q)))
    return meta.ljust(META_BYTES, b"\0")


def board_blob(board: str, temp_mask: np.ndarray, tests, regions, pad_w: int, pad_h: int) -> bytes:
    grid = TileGrid(160, 120, REGION)
    padded_mask = np.ones((pad_h, pad_w), np.uint8)
    padded_mask[:temp_mask.shape[0], :temp_mask.shape[1]] = temp_mask
    body = bytearray()
    body += b"".join(struct.pack("<HH", x, y) for x, y in regions).ljust(4 * MAX_REGIONS, b"\0")
    for name, _, _, boxes, _ in tests:
        assert len(boxes) <= MAX_BOXES
        t = name.encode()[:31].ljust(32, b"\0") + struct.pack("<I", len(boxes))
        for x1, y1, x2, y2, k in boxes:
            t += struct.pack("<4HB3x", x1, y1, x2, y2, int(k) - 1)
        body += t.ljust(512, b"\0")
    for name, _, _, boxes, _ in tests:
        reached = set()
        for x0, y0 in regions:
            meta = region_meta(boxes, x0, y0, grid)
            body += meta
            n = struct.unpack_from("<I", meta, 20)[0]
            reached.update(meta[24 + 76 + 8 * k + 1] for k in range(n))
        for i in sorted(set(range(len(boxes))) - reached):
            x1, y1, x2, y2, _ = boxes[i]
            print(f"  note: {name} defect {i} ({x2 - x1}x{y2 - y1} px) has no tile holding 70% "
                  "of it: it counts as a miss for every model (unreachable)")
    body += np.packbits(padded_mask, axis=-1).tobytes()
    total = 64 + len(body)
    total += -total % 4
    head = MAGIC + struct.pack("<7I4f4sI", VERSION, pad_w, pad_h, len(regions), len(tests),
                               temp_mask.shape[1], temp_mask.shape[0],
                               FID_SIZE, FID_OFFSET, MARK_SIZE, MARK_DX,
                               board.encode().ljust(4, b"\0"), total)
    blob = head.ljust(64, b"\0") + bytes(body)
    return blob.ljust(total, b"\0")


def render_sheet(rgb: np.ndarray, mm_per_px: float, dpi: int) -> Image.Image:
    """Board plus corner squares and the top-left marker, at the print scale."""
    pad_h, pad_w = rgb.shape[:2]
    k = mm_per_px * dpi / 25.4          # dots per board pixel
    margin = FID_OFFSET + FID_SIZE / 2
    w = int(round((pad_w + 2 * margin) * k))
    h = int(round((pad_h + 2 * margin) * k))
    img = Image.new("RGB", (w, h), (255, 255, 255))
    board = Image.fromarray(rgb).resize((int(round(pad_w * k)), int(round(pad_h * k))),
                                        Image.LANCZOS)
    img.paste(board, (int(round(margin * k)),) * 2)
    draw = ImageDraw.Draw(img)

    def square(cx, cy, side):
        draw.rectangle([round((cx - side / 2 + margin) * k), round((cy - side / 2 + margin) * k),
                        round((cx + side / 2 + margin) * k) - 1,
                        round((cy + side / 2 + margin) * k) - 1], fill=(0, 0, 0))

    for cx in (-FID_OFFSET, pad_w + FID_OFFSET):
        for cy in (-FID_OFFSET, pad_h + FID_OFFSET):
            square(cx, cy, FID_SIZE)
    square(-FID_OFFSET + MARK_DX, -FID_OFFSET, MARK_SIZE)
    return img


def make_pdf(sheets, page: str, out: Path, board_mm: float | None = None) -> None:
    """board_mm: print the board (without the corner squares) this wide;
    default: as large as the page allows."""
    w_in, h_in, dpi = PAGES[page]
    margin_mm, label_mm = 8.0, 12.0
    avail_w = w_in * 25.4 - 2 * margin_mm
    avail_h = h_in * 25.4 - 2 * margin_mm - 2 * label_mm
    pad_h, pad_w = sheets[0][2].shape[:2]
    extent = 2 * (FID_OFFSET + FID_SIZE / 2)
    mm_per_px = min(avail_w / (pad_w + extent), avail_h / (pad_h + extent))
    if board_mm is not None:
        mm_per_px = min(mm_per_px, board_mm / pad_w)
    dots_mm = dpi / 25.4
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", int(4.0 * dots_mm))
        small = ImageFont.truetype("DejaVuSans.ttf", int(2.8 * dots_mm))
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", int(4.0 * dots_mm))
            small = ImageFont.truetype("arial.ttf", int(2.8 * dots_mm))
        except OSError:
            font = small = ImageFont.load_default()
    pages = []
    for label, note, rgb in sheets:
        pg = Image.new("RGB", (int(w_in * dpi), int(h_in * dpi)), (255, 255, 255))
        sheet = render_sheet(rgb, mm_per_px, dpi)
        x = (pg.width - sheet.width) // 2
        y = (pg.height - sheet.height) // 2
        pg.paste(sheet, (x, y))
        d = ImageDraw.Draw(pg)
        tw = d.textlength(label, font=font)
        d.text(((pg.width - tw) / 2, y - 11 * dots_mm), label, fill=(0, 0, 0), font=font)
        tw = d.textlength(note, font=small)
        d.text(((pg.width - tw) / 2, y + sheet.height + 4 * dots_mm), note, fill=(90, 90, 90),
               font=small)
        pages.append(pg)
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=dpi, quality=88)
    print(f"wrote {out}: {len(pages)} pages, board {pad_w * mm_per_px:.0f} x "
          f"{pad_h * mm_per_px:.0f} mm, {1 / mm_per_px:.1f} board px per mm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/PKU-DATASET")
    ap.add_argument("--boards", default=",".join(BOARDS))
    ap.add_argument("--blob", default="firmware/pcb_bench/models/pku_full/fullboard.bin")
    ap.add_argument("--out-dir", default="live/prints/pku_full")
    ap.add_argument("--pages", default="letter,tabloid")
    ap.add_argument("--sections", default="06:12,06:8",
                    help="board:region pairs printed on their own (the /demo page's "
                         "'Section N only' mode; its SECTIONS list must match)")
    ap.add_argument("--section-mm", type=float, default=70.0,
                    help="printed width of a section (640 board px)")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    for board in args.boards.split(","):
        temp_rgb, temp_mask, thr, tests = load_pair(root, board)
        pad_h, pad_w = padded(temp_rgb.shape[0]), padded(temp_rgb.shape[1])
        regions = [(x, y) for y in origins(pad_h) for x in origins(pad_w)]
        print(f"board {board}: {temp_rgb.shape[1]}x{temp_rgb.shape[0]} px (padded {pad_w}x{pad_h}), "
              f"levels (r, g) = {thr}, {len(regions)} regions")
        blob += board_blob(board, temp_mask, tests, regions, pad_w, pad_h)

        # Padding: plain solder mask (the median no-copper colour), the same
        # in the template and every test, so it is never a difference.
        fill = np.median(temp_rgb[temp_mask == 1], axis=0).astype(np.uint8)
        sheets = [(f"FULL BOARD {board}  -  TEMPLATE",
                   f"Phone page: Full board, board {board}, 1. TEMPLATE. Whole sheet in the "
                   "photo, all 4 corner squares visible.", pad_to(temp_rgb, fill))]
        for k, (name, kind, rgb, boxes, shift) in enumerate(tests):
            kinds = sorted({CLASS_NAMES[int(b[4])] for b in boxes})
            sheets.append((f"FULL BOARD {board}  -  TEST {k + 1}  -  {', '.join(kinds)}  "
                           f"({len(boxes)} defects)",
                           f"{name}.  Phone page: Full board, board {board}, test {k + 1}, 2. TEST.",
                           pad_to(rgb, fill)))
            print(f"  test {k + 1}: {name}  {len(boxes)} x {', '.join(kinds)}, shift {shift}")

            key = Image.fromarray(pad_to(rgb, fill))
            d = ImageDraw.Draw(key)
            try:
                kfont = ImageFont.truetype("DejaVuSans.ttf", 40)
            except OSError:
                kfont = ImageFont.load_default()
            for x0, y0 in regions:
                d.rectangle([x0, y0, x0 + REGION - 1, y0 + REGION - 1], outline=(0, 160, 255),
                            width=3)
            for x1, y1, x2, y2, c in boxes:
                d.rectangle([x1 - 10, y1 - 10, x2 + 10, y2 + 10], outline=(255, 0, 0), width=8)
                d.text((x1, max(0, y1 - 50)), CLASS_NAMES[int(c)], fill=(255, 0, 0), font=kfont)
            key.thumbnail((1800, 1800))
            key.save(out_dir / f"key_board{board}_test{k + 1}.jpg", quality=90)

        for page in args.pages.split(","):
            make_pdf(sheets, page, out_dir / f"pcb_full_board{board}_{page}.pdf")

        # One region printed on its own, like the ablation cut-outs: the same
        # corner squares, so the /demo page finds it the same way.
        for item in filter(None, args.sections.split(",")):
            sb, sr = item.split(":")
            if sb != board:
                continue
            r = int(sr)
            x0, y0 = regions[r]
            cut = lambda a: a[y0:y0 + REGION, x0:x0 + REGION]
            sec = [(f"BOARD {board}  SECTION {r}  -  TEMPLATE",
                    f"Phone page /demo: 'Section {r} only', 1. TEMPLATE. All 4 corner squares in view.",
                    cut(pad_to(temp_rgb, fill)))]
            for k, (name, kind, rgb, boxes, shift) in enumerate(tests):
                inside = [b for b in boxes if b[0] >= x0 and b[2] <= x0 + REGION
                          and b[1] >= y0 and b[3] <= y0 + REGION]
                kinds = sorted({CLASS_NAMES[int(b[4])] for b in inside})
                what = f"{len(inside)} x {', '.join(kinds)}" if inside else "no defects in this section"
                sec.append((f"BOARD {board}  SECTION {r}  -  TEST {k + 1}  ({what})",
                            f"{name}.  Phone page /demo: 'Section {r} only', 2. TEST.",
                            cut(pad_to(rgb, fill))))
            make_pdf(sec, "letter", out_dir / f"pcb_section{r}_board{board}_letter.pdf",
                     board_mm=args.section_mm)

    out = Path(args.blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(blob))
    print(f"wrote {out} ({len(blob) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
