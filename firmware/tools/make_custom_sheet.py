"""Print sheets for ANY PCB: a template image and a defective image of the same board.

For the full-board page's "Custom board" mode (firmware/pcb_bench/FULL_BOARD.md).
The models learned copper at 22.4 px per real millimetre, so the images are
resampled to that scale first. For that, the tool needs ONE of:

* ``--width-mm``   the real width of the board as it fills the image;
* ``--pitch-px``   the distance in image pixels between two neighbouring pins
                   of a 2.54 mm (0.1 in) header, the way data/pku.py measured PKU;
* ``--px-per-mm``  the image scale, if you know it.

The test image is aligned to the template (best whole-pixel shift by phase
correlation) unless ``--no-align``. Then both are padded so the board splits
into 640 px regions on the 120 px tile grid, and printed with the same corner
squares as the stored full boards. The print size does not matter.

Each sheet shows a size code such as ``2920 x 2320``: type it into the page
(Board: Custom). It is the padded board size in pixels at 22.4 px/mm.

Usage::

    python firmware/tools/make_custom_sheet.py --template good.jpg --test bad.jpg \\
        --width-mm 100 --name myboard
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_fullboard as mf  # noqa: E402
from binarize import binarize_board  # noqa: E402
from pku import resample, shift_image, target_px_per_mm  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def load(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def phase_shift(a: np.ndarray, b: np.ndarray, limit: int = 64) -> tuple[int, int]:
    """(dx, dy) such that shift_image(b, dx, dy) best matches a."""
    ga = a.astype(np.float32).mean(axis=2)
    gb = b.astype(np.float32).mean(axis=2)
    ga -= ga.mean()
    gb -= gb.mean()
    f = np.fft.fft2(ga) * np.conj(np.fft.fft2(gb))
    r = np.fft.ifft2(f / (np.abs(f) + 1e-6)).real
    h, w = r.shape
    best, dxy = -np.inf, (0, 0)
    for dy in range(-limit, limit + 1):
        for dx in range(-limit, limit + 1):
            v = r[dy % h, dx % w]
            if v > best:
                best, dxy = v, (dx, dy)
    # r peaks at the shift taking b to a; shift_image(img, dx, dy) moves content by (-dx, -dy)
    return -dxy[0], -dxy[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True, help="defect-free image")
    ap.add_argument("--test", required=True, help="defective image of the same board")
    scale = ap.add_mutually_exclusive_group(required=True)
    scale.add_argument("--width-mm", type=float, help="real board width shown in the image")
    scale.add_argument("--pitch-px", type=float, help="image px between 2.54 mm header pins")
    scale.add_argument("--px-per-mm", type=float, help="image scale")
    ap.add_argument("--name", default="custom")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--out-dir", default="live/prints/custom")
    ap.add_argument("--pages", default="letter,tabloid")
    args = ap.parse_args()

    temp = load(args.template)
    test = load(args.test)
    if test.shape != temp.shape:
        print(f"test image {test.shape[1]}x{test.shape[0]} resized to the template's "
              f"{temp.shape[1]}x{temp.shape[0]}")
        test = np.asarray(Image.fromarray(test).resize((temp.shape[1], temp.shape[0]),
                                                       Image.LANCZOS))
    if args.width_mm:
        px_mm = temp.shape[1] / args.width_mm
    elif args.pitch_px:
        px_mm = args.pitch_px / 2.54
    else:
        px_mm = args.px_per_mm
    k = target_px_per_mm() / px_mm
    temp = resample(temp, k)
    test = resample(test, k)
    if not args.no_align:
        dx, dy = phase_shift(temp, test)
        test = shift_image(test, dx, dy)
        print(f"test aligned to the template: shift ({dx}, {dy}) px at the training scale")
    h, w = temp.shape[:2]
    if w < 640 or h < 640:
        raise SystemExit(f"the board is {w}x{h} px at 22.4 px/mm ({w / 22.4:.0f} x {h / 22.4:.0f} mm): "
                         "it must be at least 640 px (28.6 mm) each way. Check the scale.")
    mask, thr = binarize_board(temp)
    fill = np.median(temp[mask == 1], axis=0).astype(np.uint8)
    t_pad, d_pad = mf.pad_to(temp, fill), mf.pad_to(test, fill)
    pw, ph = t_pad.shape[1], t_pad.shape[0]
    n_regions = len(mf.origins(pw)) * len(mf.origins(ph))
    code = f"{pw} x {ph}"
    print(f"{args.name}: scale x{k:.3f} -> {w}x{h} px = {w / 22.4:.1f} x {h / 22.4:.1f} mm, "
          f"padded {code}, {n_regions} regions, copper levels on the image (r, g) = {thr}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    note = f"Phone page /full: Board = Custom, size {code}."
    sheets = [(f"CUSTOM {args.name}  -  TEMPLATE  -  size {code}", note, t_pad),
              (f"CUSTOM {args.name}  -  TEST  -  size {code}", note, d_pad)]
    for page in args.pages.split(","):
        mf.make_pdf(sheets, page, out_dir / f"custom_{args.name}_{page}.pdf")
    Image.fromarray(d_pad).save(out_dir / f"custom_{args.name}_test_scaled.png")
    Image.fromarray(t_pad).save(out_dir / f"custom_{args.name}_template_scaled.png")


if __name__ == "__main__":
    main()
