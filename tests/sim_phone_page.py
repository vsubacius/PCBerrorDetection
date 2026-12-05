"""Simulate a portrait phone photo of a printed page: the wanted sheet, its
label, and the top of the other sheet on the page (with its corner squares) all
in view. Checks that the color live path picks the right corner squares.

    python tests/sim_phone_page.py --harness <exe> --board 0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_REPO = Path(__file__).resolve().parents[1]
for sub in ("data", "training", "firmware/tools", "tests"):
    sys.path.insert(0, str(_REPO / sub))

from make_color_prints import color_crops, find_row, render_color  # noqa: E402
from make_prints import read_blob  # noqa: E402
from sim_color_live import to_rgb565  # noqa: E402
import json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--blob", default="firmware/pcb_bench/models/pku_ablation/boards.bin")
    ap.add_argument("--names", default="firmware/pcb_bench/models/pku_ablation/names.txt")
    ap.add_argument("--board", type=int, default=0)
    ap.add_argument("--other", type=int, default=1, help="the other sheet on the page")
    ap.add_argument("--show", type=float, default=0.35, help="fraction of the other sheet in view")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    names = Path(args.names).read_text().strip().split(",")
    raw = Path(args.blob).read_bytes()
    n = len(read_blob(Path(args.blob)))
    packed = 640 * 640 // 8
    start = 64 + 512 * n + 2 * packed * args.board
    pc_temp = np.unpackbits(np.frombuffer(raw, np.uint8, packed, start + packed)).reshape(640, 640)
    idx = json.loads(Path("data/PKU-crops/index.json").read_text())
    rows = idx["rows"] if "rows" in idx else idx[[k for k in idx if k != "meta"][0]]
    sheets = []
    for b in (args.board, args.other):
        test_rgb, temp_rgb, *_ = color_crops(Path("data/PKU-DATASET"), find_row(rows, names[b]))
        sheets.append(render_color(test_rgb, 2.0))
    s = sheets[0].shape[0]
    gap = int(0.12 * s)
    page = Image.new("RGB", (int(s * 1.3), 2 * s + 3 * gap), (255, 255, 255))
    x0 = (page.width - s) // 2
    page.paste(Image.fromarray(sheets[0]), (x0, gap))
    page.paste(Image.fromarray(sheets[1]), (x0, 2 * gap + s))
    d = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("arial.ttf", int(0.035 * s))
    except OSError:
        font = ImageFont.load_default()
    for k, b in enumerate((args.board, args.other)):
        d.text((x0, gap // 3 + k * (s + gap)), f"Board {b} TEST  {names[b]}", fill=(0, 0, 0), font=font)
    # portrait crop: the wanted sheet plus `show` of the other one
    top = int(gap * 0.2)
    bottom = 2 * gap + s + int(args.show * s)
    crop = page.crop((0, top, page.width, bottom))
    k = min(1200 / crop.width, 1600 / crop.height)
    w, h = int(crop.width * k), int(crop.height * k)
    img = crop.resize((w, h), Image.LANCZOS).rotate(2.0, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    canvas = Image.new("RGB", (1200, 1600), (190, 180, 170))
    canvas.paste(img, ((1200 - w) // 2, 0))
    canvas = canvas.filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(canvas, np.float32) + np.random.default_rng(0).normal(0, 3, (1600, 1200, 3))
    frame = np.clip(a, 0, 255).astype(np.uint8)
    if args.out:
        Image.fromarray(frame).save(args.out)
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "f.rgb").write_bytes(to_rgb565(frame))
        (t / "temp.bin").write_bytes(pc_temp.astype(np.uint8).tobytes())
        res = subprocess.run([args.harness, str(t / "f.rgb"), "1200", "1600", str(t / "temp.bin"),
                              "-1", "-1", str(t / "out.bin")], capture_output=True, text=True)
        print(res.stdout.strip() or res.stderr.strip())


if __name__ == "__main__":
    main()
