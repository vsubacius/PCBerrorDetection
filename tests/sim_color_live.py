"""Simulate the color live demo on the PC: printed color sheet -> camera -> chip.

Renders the template and test sheets of a demo board (make_color_prints.py),
fakes a camera shot of each (rotation, perspective, mirror, vignetting, blur,
noise, a white-balance cast, RGB565), runs them through the firmware's color
path compiled for the host (tests/live_color_harness.cpp: t then c), and
scores the result with the float ONNX student at the firmware's thresholds.

    python tests/sim_color_live.py --harness <exe> --board 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_REPO = Path(__file__).resolve().parents[1]
for sub in ("data", "training", "firmware/tools"):
    sys.path.insert(0, str(_REPO / sub))

from make_color_prints import color_crops, find_row, render_color  # noqa: E402
from make_prints import BOARD_PX, read_blob  # noqa: E402


def fake_camera(sheet_rgb: np.ndarray, w: int, h: int, board_px: float, rng,
                angle: float, mirror: bool, blur: float = 1.2, noise: float = 3.0) -> np.ndarray:
    img = Image.fromarray(sheet_rgb)
    # sheet pixels per board pixel in the render
    k = sheet_rgb.shape[0] / (BOARD_PX + 2 * (60 + 56))
    target = int(round(sheet_rgb.shape[0] * board_px / (BOARD_PX * k)))
    img = img.resize((target, target), Image.LANCZOS)
    if mirror:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    canvas.paste(img, ((w - img.width) // 2 + 15, (h - img.height) // 2 - 10))
    # mild perspective
    coeffs = (1.0, 0.01, -8, -0.006, 1.0, 5, 1.5e-5, -1.0e-5)
    canvas = canvas.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC,
                              fillcolor=(255, 255, 255))
    canvas = canvas.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(canvas, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    a *= (0.95 - 0.25 * r2)[..., None]                     # vignetting + exposure
    a *= np.array([0.93, 1.0, 1.06], np.float32)           # white-balance cast
    a += rng.normal(0, noise, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def to_rgb565(a: np.ndarray) -> bytes:
    r = a[..., 0].astype(np.uint16) >> 3
    g = a[..., 1].astype(np.uint16) >> 2
    b = a[..., 2].astype(np.uint16) >> 3
    p = (r << 11) | (g << 5) | b
    return p.astype(">u2").tobytes()


def run(exe, frame, w, h, temp01, tr, tg, tmp: Path, tag: str):
    (tmp / f"{tag}.rgb").write_bytes(to_rgb565(frame))
    (tmp / "temp.bin").write_bytes(temp01.astype(np.uint8).tobytes())
    out = tmp / f"{tag}.out"
    res = subprocess.run([str(exe), str(tmp / f"{tag}.rgb"), str(w), str(h),
                          str(tmp / "temp.bin"), str(tr), str(tg), str(out)],
                         capture_output=True, text=True)
    line = res.stdout.strip() + res.stderr.strip()
    kv = dict(x.split("=", 1) for x in line.split(" msg=")[0].split())
    kv["msg"] = line.split(" msg=")[-1]
    board = np.frombuffer(out.read_bytes(), np.uint8).reshape(BOARD_PX, BOARD_PX) \
        if out.exists() else None
    return kv, board


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--blob", default="firmware/pcb_bench/models/pku_demo/boards.bin")
    ap.add_argument("--names", default="06_open_circuit_03_1942_0324,11_short_04_0623_0604,"
                    "06_mouse_bite_04_0943_0306,11_spur_08_0623_0604,"
                    "06_spurious_copper_06_2228_1280,11_missing_hole_09_0623_0000")
    ap.add_argument("--boards", default="0,1,2,3,4,5")
    ap.add_argument("--res", default="1600x1200")
    ap.add_argument("--board-px", type=float, default=830.0, help="board side in camera px")
    ap.add_argument("--onnx", default="firmware/pcb_bench/models/pku/student_c2.onnx")
    ap.add_argument("--out", default=None, help="folder for PNGs")
    ap.add_argument("--majority", action="store_true", help="3x3 majority filter (experiment)")
    ap.add_argument("--stored", action="store_true",
                    help="test against the stored PC template (no camera template)")
    ap.add_argument("--blur", type=float, default=1.2)
    ap.add_argument("--noise", type=float, default=3.0)
    args = ap.parse_args()

    import onnxruntime as ort
    from tiling import TileGrid  # noqa: F401
    from tile_dataset import TileData

    w, h = (int(v) for v in args.res.split("x"))
    blob = read_blob(Path(args.blob))
    raw = Path(args.blob).read_bytes()
    n = len(blob)
    thr = np.frombuffer(raw, np.float32, 6, 16)
    packed = 640 * 640 // 8
    idx = json.loads(Path("data/PKU-crops/index.json").read_text())
    rows = idx["rows"] if "rows" in idx else idx[[k for k in idx if k != "meta"][0]]
    names = args.names.split(",")
    sess = ort.InferenceSession(args.onnx)
    grid = TileData.load("data/tiles_pku/pku_tiles_t160_s120.npz", "test").grid
    rng = np.random.default_rng(0)
    exe = Path(args.harness)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for b in (int(x) for x in args.boards.split(",")):
            start = 64 + 512 * n + 2 * packed * b
            pc_test = np.unpackbits(np.frombuffer(raw, np.uint8, packed, start)).reshape(640, 640)
            pc_temp = np.unpackbits(np.frombuffer(raw, np.uint8, packed, start + packed)).reshape(640, 640)
            row = find_row(rows, names[b])
            test_rgb, temp_rgb, *_ = color_crops(Path("data/PKU-DATASET"), row)
            if blob[b][2]:   # clean boards: the template sheet is also the test sheet
                test_rgb = temp_rgb
            sheet_scale = 2.0
            t_sheet = render_color(temp_rgb, sheet_scale)
            s_sheet = render_color(test_rgb, sheet_scale)
            fr_t = fake_camera(t_sheet, w, h, args.board_px, rng, 2.0, True, args.blur, args.noise)
            fr_s = fake_camera(s_sheet, w, h, args.board_px, rng, 2.6, True, args.blur, args.noise)
            kv_t, cam_temp = run(exe, fr_t, w, h, pc_temp, -1, -1, tmp, "t")
            if cam_temp is None or kv_t["ok"] != "1":
                print(f"board {b}: TEMPLATE FAILED {kv_t}")
                continue
            if args.stored:   # what 'c' does without 't': the stored PC template
                cam_temp = pc_temp.astype(np.uint8)
                kv_s, cam_test = run(exe, fr_s, w, h, cam_temp, -1, -1, tmp, "s")
            else:
                kv_s, cam_test = run(exe, fr_s, w, h, cam_temp, kv_t["t_red"], kv_t["t_green"], tmp, "s")
            if cam_test is None or kv_s["ok"] != "1":
                print(f"board {b}: TEST FAILED {kv_s}")
                continue
            if args.majority:
                def maj(b):
                    p = np.pad(b.astype(np.int16), 1, mode="edge")
                    s3 = sum(p[1 + dy:641 + dy, 1 + dx:641 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                    return (s3 >= 5).astype(np.uint8)
                cam_test, cam_temp = maj(cam_test), maj(cam_temp)
            xs = np.stack([grid.cut(cam_test), grid.cut((cam_test ^ cam_temp).astype(np.uint8))], 1)
            logits = np.concatenate([sess.run(None, {sess.get_inputs()[0].name:
                                                     xs[i:i + 1].astype(np.float32)})[0]
                                     for i in range(len(xs))])
            fired = logits > thr[None, :]
            meta = raw[64 + 512 * b: 64 + 512 * (b + 1)]
            y_mask = np.frombuffer(meta, np.uint8, 25, 24)
            hit = sum(bool(fired[t].astype(int) @ (1 << np.arange(6)) & y_mask[t]) for t in range(25))
            cls_names = ["open", "short", "mousebite", "spur", "copper", "missing_hole"]
            fires = [(t, cls_names[c]) for t, c in zip(*np.nonzero(fired))]
            pos = [(t, [cls_names[c] for c in range(6) if y_mask[t] >> c & 1]) for t in range(25) if y_mask[t]]
            print(f"board {b} {names[b]}: template t=({kv_t['t_red']},{kv_t['t_green']}) "
                  f"orient {kv_t['orientation']} board {kv_t['board_px']}px; "
                  f"test shift {kv_s['shift']} diff {kv_s['mismatch_pct']}% refine {kv_s.get('refine')}; "
                  f"cam vs PC test agree {(cam_test == pc_test).mean():.3f}, "
                  f"cam vs PC temp agree {(cam_temp == pc_temp).mean():.3f}; "
                  f"xor px cam {int((cam_test ^ cam_temp).sum())} PC {int((pc_test ^ pc_temp).sum())}")
            print(f"   labels {pos}; fired {len(fires)}: {fires[:12]}; positive tiles hit {hit}/{len(pos)}")
            if out_dir:
                Image.fromarray(fr_s).resize((800, 600)).save(out_dir / f"sim_frame_board{b}.jpg")
                row_img = np.concatenate([cam_test, cam_temp, cam_test ^ cam_temp, pc_test], 1) * 255
                Image.fromarray(row_img.astype(np.uint8)).save(out_dir / f"sim_result_board{b}.png")


if __name__ == "__main__":
    main()
