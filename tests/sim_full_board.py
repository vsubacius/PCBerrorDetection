"""End-to-end check of the full-board mode without the chip.

1. Simulates phone photos of the printed full-board sheets (perspective, a
   tilt, print colour shift, uneven light, blur, sensor noise, JPEG; optionally
   the phone held upside down).
2. Serves the real /full page (main/full_page.hpp) and a /fullboard.json made
   from fullboard.bin, and drives the page in headless Chromium with those
   photos, exactly as an iPhone would.
3. Every region the page uploads goes through the chip's own region code
   (main/live.cpp, via tests/full_region_harness.cpp): level fit, binarize,
   shift search, local refinement, gate. The result is compared with the PC
   binarization of the same region. A stand-in "oracle" model fires the true
   classes on tiles the gate lets through, so the page's merging and drawing
   are checked too.

Usage::

    g++ -O2 -std=c++17 -Ifirmware/pcb_bench/main tests/full_region_harness.cpp \
        firmware/pcb_bench/main/live.cpp firmware/pcb_bench/main/gate.cpp -o /tmp/full_region_harness
    python tests/sim_full_board.py --root data/PKU-DATASET --board 06 --test 1
"""

from __future__ import annotations

import argparse
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageFilter

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "firmware" / "tools"))
sys.path.insert(0, str(_REPO / "data"))

import make_fullboard as mf  # noqa: E402
from binarize import binarize_board  # noqa: E402

CLASSES = ["open", "short", "mousebite", "spur", "copper", "missing_hole"]
WARP, MARGIN = 652, 6


def parse_blob(path: Path):
    data = path.read_bytes()
    at, boards = 0, []
    while at + 64 <= len(data) and data[at:at + 4] == b"PCBF":
        (ver, w, h, nr, nt, pw, ph, fid, off, mark, mdx, name, total) = struct.unpack_from(
            "<7I4f4sI", data, at + 4)
        p = at + 64
        regions = [struct.unpack_from("<HH", data, p + 4 * i) for i in range(nr)]
        p += 256
        tests = []
        for t in range(nt):
            tname = data[p:p + 32].split(b"\0")[0].decode()
            nb = struct.unpack_from("<I", data, p + 32)[0]
            boxes = [list(struct.unpack_from("<4HB", data, p + 36 + 12 * k)) for k in range(nb)]
            tests.append({"name": tname, "boxes": boxes})
            p += 512
        metas = []
        for t in range(nt):
            row = []
            for r in range(nr):
                m = data[p:p + 512]
                n = struct.unpack_from("<I", m, 20)[0]
                row.append({"y": list(m[24:49]), "ign": list(m[49:74]),
                            "defects": [(m[100 + 8 * k], m[101 + 8 * k],
                                         struct.unpack_from("<I", m, 104 + 8 * k)[0])
                                        for k in range(n)]})
                p += 512
            metas.append(row)
        packed = np.frombuffer(data, np.uint8, count=w // 8 * h, offset=p).reshape(h, w // 8)
        boards.append({"name": name.split(b"\0")[0].decode(), "w": w, "h": h, "pw": pw, "ph": ph,
                       "fid": fid, "off": off, "mark": mark, "mdx": mdx,
                       "regions": [list(r) for r in regions], "tests": tests, "metas": metas,
                       "template": np.unpackbits(packed, axis=1)})
        at += total
    return boards


def page_parts() -> tuple[str, str, str]:
    """(/fullcommon.js, /full, /demo) exactly as the firmware serves them."""
    src = (_REPO / "firmware/pcb_bench/main/full_page.hpp").read_text()
    js = re.search(r'R"JS\((.*?)\)JS"', src, re.S).group(1)
    pages = re.findall(r'R"HTML\((.*?)\)HTML"', src, re.S)
    return js, pages[0], pages[1]


def fake_photo(rgb: np.ndarray, seed: int, flip: bool, size=(4032, 3024),
               gain=(1.0, 1.0, 1.0), slope=0.22, lens=0.0, curl=0.0) -> bytes:
    """A phone photo of the printed sheet.

    lens: radial (barrel) distortion k1 of the phone lens; curl: the paper is
    not flat, a wave of this many photo pixels across the sheet. Both bend
    straight lines, which a 4-corner homography cannot follow."""
    rng = np.random.default_rng(seed)
    sheet = mf.render_sheet(rgb, 0.0704, 300)            # ~ letter print at 300 dpi
    arr = np.asarray(sheet, np.float32)
    # printer + camera colour: lift blacks, compress, slight cast
    arr = 18 + arr * np.array([0.86, 0.90, 0.84])
    sheet = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    W, H = size
    bg = Image.new("RGB", size, (96, 84, 70))
    paper = Image.new("RGB", (sheet.width + 160, sheet.height + 260), (240, 238, 232))
    paper.paste(sheet, (80, 130))
    s = min(W * 0.92 / paper.width, H * 0.92 / paper.height)
    paper = paper.resize((int(paper.width * s), int(paper.height * s)), Image.LANCZOS)
    ox, oy = (W - paper.width) // 2, (H - paper.height) // 2
    mask = Image.new("L", paper.size, 255)
    # perspective: move the four corners a little
    j = lambda: rng.uniform(-0.035, 0.035) * W
    quad = [(ox + j(), oy + j()), (ox + j(), oy + paper.height + j()),
            (ox + paper.width + j(), oy + paper.height + j()), (ox + paper.width + j(), oy + j())]
    coeffs = _persp_coeffs(quad, [(0, 0), (0, paper.height), (paper.width, paper.height),
                                  (paper.width, 0)])
    warped = paper.transform(size, Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(0, 0, 0))
    m = mask.transform(size, Image.PERSPECTIVE, coeffs, Image.BILINEAR, fillcolor=0)
    bg.paste(warped, (0, 0), m)
    a = np.asarray(bg, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    light = 0.82 + slope * (xx / W) + 0.08 * np.sin(yy / H * 3.0)
    if lens or curl:
        cx, cy, r2n = W / 2, H / 2, (W / 2) ** 2 + (H / 2) ** 2
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / r2n
        f = 1 + lens * r2
        sx = cx + (xx - cx) * f + curl * np.sin(yy / H * np.pi * 1.3 + seed)
        sy = cy + (yy - cy) * f + curl * np.sin(xx / W * np.pi * 1.1 + 2 * seed)
        x0 = np.clip(sx.astype(np.int32), 0, W - 2); y0 = np.clip(sy.astype(np.int32), 0, H - 2)
        ax = np.clip(sx - x0, 0, 1)[..., None]; ay = np.clip(sy - y0, 0, 1)[..., None]
        a = ((1 - ay) * ((1 - ax) * a[y0, x0] + ax * a[y0, x0 + 1])
             + ay * ((1 - ax) * a[y0 + 1, x0] + ax * a[y0 + 1, x0 + 1]))
    a = a * light[..., None] * np.asarray(gain) + rng.normal(0, 3.0, a.shape)
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))
    if flip:
        img = img.rotate(180)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _persp_coeffs(src, dst):
    # PIL wants the inverse map: output (x, y) -> input; solve 8 coefficients.
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/PKU-DATASET")
    ap.add_argument("--blob", default="firmware/pcb_bench/models/pku_full/fullboard.bin")
    ap.add_argument("--harness", default="/tmp/full_region_harness")
    ap.add_argument("--board", default="06")
    ap.add_argument("--test", type=int, default=1)
    ap.add_argument("--flip", action="store_true", help="photos upside down")
    ap.add_argument("--out", default="/tmp/sim_full")
    ap.add_argument("--custom", default="",
                    help="custom board: prefix of make_custom_sheet.py's *_template_scaled.png / "
                         "*_test_scaled.png (e.g. live/prints/custom/custom_myboard)")
    ap.add_argument("--direct", action="store_true",
                    help="give the page the scaled board images themselves (no print, no photo)")
    ap.add_argument("--test-gain", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                    help="R G B gain of the TEST photo only (a different exposure / white balance)")
    ap.add_argument("--test-slope", type=float, default=0.22,
                    help="left-to-right light change in the TEST photo (template: 0.22)")
    ap.add_argument("--lens", type=float, nargs=2, default=[0.0, 0.0],
                    help="barrel distortion k1 of the TEMPLATE and TEST photos (a real phone: ~0.01-0.03)")
    ap.add_argument("--curl", type=float, nargs=2, default=[0.0, 0.0],
                    help="paper not flat: wave amplitude in photo px, TEMPLATE and TEST photo")
    ap.add_argument("--cap", action="store_true",
                    help="with --demo: turn on the demo cap for this test sheet")
    ap.add_argument("--fake-fp", action="store_true",
                    help="the oracle also fires 'open' (low score) on gated tiles with no defect, "
                         "like the real models on photos")
    ap.add_argument("--section", type=int, default=-1,
                    help="with --demo: photograph only this 640 region (a section print)")
    ap.add_argument("--demo", action="store_true", help="drive the simple /demo page (board 06)")
    ap.add_argument("--no-stored", action="store_true",
                    help="do not serve /fulltpl.bin (firmware before the page aligned to it)")
    ap.add_argument("--chromium", default="", help="browser binary, if Playwright has none")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    boards = parse_blob(Path(args.blob))
    if args.custom:
        t_img = np.asarray(Image.open(args.custom + "_template_scaled.png").convert("RGB"))
        d_img = np.asarray(Image.open(args.custom + "_test_scaled.png").convert("RGB"))
        _, thr = binarize_board(t_img)
        test_mask, _ = binarize_board(d_img, thresholds=thr)
        bi, t = 99, 0
        B = {"name": "custom", "w": t_img.shape[1], "h": t_img.shape[0], "template": None,
             "regions": [[x, y] for y in mf.origins(t_img.shape[0]) for x in mf.origins(t_img.shape[1])]}
        images = (t_img, d_img)
    else:
        bi = [b["name"] for b in boards].index(args.board)
        B = boards[bi]
        temp_rgb, temp_mask, thr, tests = mf.load_pair(Path(args.root), args.board)
        fill = np.median(temp_rgb[temp_mask == 1], axis=0).astype(np.uint8)
        t = args.test - 1
        test_rgb = tests[t][2]
        test_mask, _ = binarize_board(test_rgb, thresholds=thr)
        pad = lambda m: np.pad(m, ((0, B["h"] - m.shape[0]), (0, B["w"] - m.shape[1])),
                               constant_values=1)
        test_mask = pad(test_mask)
        images = (mf.pad_to(temp_rgb, fill), mf.pad_to(test_rgb, fill))
    if args.section >= 0:
        sx, sy = B["regions"][args.section]
        images = tuple(a[sy:sy + 640, sx:sx + 640] for a in images)
    if args.direct:
        Image.fromarray(images[0]).save(out / "template.png")
        Image.fromarray(images[1]).save(out / "test.png")
        files = (out / "template.png", out / "test.png")
    else:
        (out / "template.jpg").write_bytes(fake_photo(images[0], 1, args.flip, lens=args.lens[0],
                                                      curl=args.curl[0]))
        (out / "test.jpg").write_bytes(fake_photo(images[1], 2, args.flip,
                                                  gain=tuple(args.test_gain), slope=args.test_slope,
                                                  lens=args.lens[1], curl=args.curl[1]))
        files = (out / "template.jpg", out / "test.jpg")

    cfg = {"warp": WARP, "margin": MARGIN, "tile": 160, "stride": 120, "classes": CLASSES,
           "models": [{"key": "oracle", "gate": 1, "label": "true classes where the gate fires"}],
           "boards": [{k: b[k] for k in ("name", "w", "h", "pw", "ph", "fid", "off", "mark",
                                         "mdx", "regions")} | {"tests": b["tests"]}
                      for b in boards]}
    stats = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body.encode() if isinstance(body, str) else body)

        def do_GET(self):
            js, full, demo = page_parts()
            if self.path == "/full":
                self.send(200, full, "text/html")
            elif self.path == "/demo":
                self.send(200, demo, "text/html")
            elif self.path == "/fullcommon.js":
                self.send(200, js, "application/javascript")
            elif self.path.startswith("/fulltpl.bin") and not args.no_stored:
                b = boards[int(parse_qs(urlparse(self.path).query)["b"][0])]
                self.send(200, np.packbits(b["template"], axis=1).tobytes(),
                          "application/octet-stream")
            elif self.path == "/fullboard.json":
                self.send(200, json.dumps(cfg), "application/json")
            else:
                self.send(404, "no", "text/plain")

        def do_POST(self):
            q = parse_qs(urlparse(self.path).query)
            n = int(self.headers["Content-Length"])
            jpeg = self.rfile.read(n)
            fb, ft, fr = int(q["fb"][0]), int(q["ft"][0]), int(q["fr"][0])
            assert fb == bi and ft in (t, -1), (fb, ft)
            img = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), np.uint16)
            assert img.shape == (WARP, 2 * WARP, 3), img.shape
            v = ((img[..., 0] >> 3) << 11) | ((img[..., 1] >> 2) << 5) | (img[..., 2] >> 3)
            rgb565 = np.stack([v >> 8, v & 255], -1).astype(np.uint8).tobytes()
            x0, y0 = B["regions"][fr]
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                (d / "r.rgb565").write_bytes(rgb565)
                if fb == 99:
                    assert (int(q["x0"][0]), int(q["y0"][0])) == (x0, y0)
                    cmd = [args.harness, d / "r.rgb565", "-", d / "t.bin", d / "m.bin",
                           q["tr"][0], q["tg"][0]]
                    print(f"  region {fr}: page levels r={q['tr'][0]} g={q['tg'][0]} (PC Otsu {thr})")
                else:
                    stored = B["template"][y0:y0 + 640, x0:x0 + 640].astype(np.uint8)
                    (d / "s.bin").write_bytes(stored.tobytes())
                    cmd = [args.harness, d / "r.rgb565", d / "s.bin", d / "t.bin", d / "m.bin"]
                res = subprocess.run(cmd, capture_output=True, text=True)
                kv = dict(p.split("=", 1) for p in res.stdout.split() if "=" in p)
                if kv.get("ok") != "1":
                    self.send(200, "FAILED: " + res.stdout, "text/plain")
                    return
                live_test = np.frombuffer((d / "t.bin").read_bytes(), np.uint8).reshape(640, 640)
            truth = test_mask[y0:y0 + 640, x0:x0 + 640]
            err = float((live_test != truth).mean() * 100)
            gate = [int(g) for g in kv["gate"].split(",")]
            if fb == 99:
                meta = {"y": [0] * 25, "ign": [0] * 25, "defects": []}
                fired = [1 if gate[k] > 5 else 0 for k in range(25)]
            else:
                meta = B["metas"][t][fr]
                fired = [meta["y"][k] if gate[k] > 5 else 0 for k in range(25)]
                if args.fake_fp:
                    fired = [f if f or gate[k] <= 5 else 1 for k, f in enumerate(fired)]
            found = [gid for cls, gid, mask in meta["defects"]
                     if any(mask >> k & 1 and fired[k] >> cls & 1 for k in range(25))]
            stats.append((fr, x0, y0, kv["tdiff_pct"], kv["after_pct"], err, sum(g > 5 for g in gate),
                          kv["tshift"], kv["shift"]))
            body = (f"OK board {B['name']} test {t} region {fr}\n"
                    f"A {kv['tdiff_pct']} {kv['after_pct']} {kv['t_red']} {kv['t_green']} 0 0 1\n"
                    f"M oracle 1 {sum(g > 5 for g in gate)} 1 "
                    + "".join(f"{f:02x}" for f in fired) + " "
                    + ("".join(f"{f:02x}" for f in fired) if fb == 99 else "00" * 25) + " "
                    + (",".join(map(str, found)) or "-") + "\n"
                    + "S oracle " + ("".join(("32" if meta["y"][k] >> c & 1 else "0a")
                                             for k in range(25) for c in range(6)
                                             if fired[k] >> c & 1) or "-") + "\nT 1\n")
            self.send(200, body, "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/" + ("demo" if args.demo else "full")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=args.chromium or None)
        pg = br.new_page(viewport={"width": 800, "height": 1400})
        pg.on("console", lambda m: print("[page]", m.text))
        pg.goto(url)
        if args.demo:
            pg.wait_for_timeout(500)
            if args.section >= 0:
                pg.select_option("#md", str(args.section))
            if args.cap:
                pg.select_option("#cap", str(t))
            with pg.expect_file_chooser() as fc:
                pg.click("#bt")
            fc.value.set_files(str(files[0]))
            pg.wait_for_function("/Template stored|not usable|wrong/.test(document.getElementById('st').textContent)", timeout=120000)
            print("template:", pg.inner_text("#st"))
            with pg.expect_file_chooser() as fc:
                pg.click("#bc")
            fc.value.set_files(str(files[1]))
            pg.wait_for_function("/^Done|Only|not usable|wrong/.test(document.getElementById('st').textContent)", timeout=600000)
            print("demo:", pg.inner_text("#st"), "|", pg.inner_text("#big"), "|", pg.inner_text("#types"), "|", pg.inner_text("#capnote"), "|", pg.inner_text("#info"))
            pg.screenshot(path=str(out / "demo.png"), full_page=True)
        else:
            pg.wait_for_function("document.getElementById('bd').options.length>0")
            if args.custom:
                pg.select_option("#bd", "custom")
                pg.fill("#cwv", str(B["w"]))
                pg.fill("#chv", str(B["h"]))
            else:
                pg.select_option("#bd", str(bi))
                pg.select_option("#ts", str(t))
            if args.direct:
                pg.check("#direct")
            with pg.expect_file_chooser() as fc:
                pg.click("#bt")
            fc.value.set_files(str(files[0]))
            pg.wait_for_function("/Template OK|FAILED/.test(document.getElementById('st').textContent)",
                                 timeout=120000)
            print("template:", pg.inner_text("#st"))
            pg.screenshot(path=str(out / "after_template.png"), full_page=True)
            if "FAILED" in pg.inner_text("#st"):
                raise SystemExit(1)
            with pg.expect_file_chooser() as fc:
                pg.click("#bc")
            fc.value.set_files(str(files[1]))
            pg.wait_for_function("/^(Done|Stopped)|FAILED/.test(document.getElementById('st').textContent)",
                                 timeout=600000)
            print("test:", pg.inner_text("#st"))
            print(pg.inner_text("#tb"))
            pg.screenshot(path=str(out / "result.png"), full_page=True)
        br.close()
    srv.shutdown()
    print("region  x0   y0  tmpl-vs-stored%  test-vs-tmpl%  test-vs-PC%  gate-tiles  tshift  shift")
    for s in sorted(stats):
        print(f"{s[0]:>5} {s[1]:>4} {s[2]:>4} {float(s[3]):>12.2f} {float(s[4]):>14.2f} "
              f"{s[5]:>11.2f} {s[6]:>10}  {s[7]:>6}  {s[8]}")


if __name__ == "__main__":
    main()
