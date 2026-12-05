# Live demo and on-device ablation (XIAO ESP32-S3 Sense)

Everything for the live tests lives in this folder (`firmware/pcb_bench/`).
The results it produces land in `live/` in the repo root (`live/results/`, `live/captures/`, `live/pcb_log.txt`).

## Builds

| Command (from this folder) | What it flashes |
|---|---|
| `.\flash_pku.ps1 -Dataset pku_ablation` | All 5 ablation models on one flash, boards 0–9, **OV3660 camera** |
| `.\flash_pku.ps1 -Dataset pku_ablation -Phone` | Same models and boards, **iPhone over Wi-Fi**, OV3660 off |
| `.\flash_pku.ps1 -Dataset pku_full` | The phone ablation build **plus full-board comparison** (whole boards 06 and 11, page `/full`). See [FULL_BOARD.md](FULL_BOARD.md) |
| `.\flash_pku.ps1 -Dataset pku_demo` | The color demo (6 held-out boards) |
| `.\flash_pku.ps1 -BuildOnly ...` | Compile only |
| `.\monitor_pku.ps1` | Serial monitor only (opening it resets the board) |

**New Windows PC:** run once, then the commands above need no extra flags:

    powershell -ExecutionPolicy Bypass -File firmware\pcb_bench\setup_windows.ps1

It needs Git and Python already. It installs ESP-IDF v5.4.2 for the ESP32-S3
in `C:\esp`, a `.venv` with pyserial/numpy/pillow, and writes the paths to
`local_paths.ps1` (not committed). Flags such as `-IdfPath` still override them.
A normal flash rewrites the partition table (6 MB app); no erase is needed.

The 5 models (`models/pku_ablation/m_*.espdl`, with their thresholds in `variants.inc`):

| key | system |
|---|---|
| `full` | gate + defect-aware KD student, input C (our system) |
| `hinton_kd` | gate + Hinton KD student, input C (prior method) |
| `no_kd` | gate + student without KD, input C |
| `input_b` | gate + student without KD, input B (test + template) |
| `baseline` | naive baseline: test only (input A), no gate, no KD |

## Print sheets

`live/prints/pku_ablation/pcb_color_prints_70mm.pdf` (or `_60mm`): a TEMPLATE and a TEST
sheet for boards 0–7. Boards 8 and 9 are clean: photograph the TEMPLATE sheet of
board 0 / board 1 twice. `key_board*.png` show where the defects are.
Regenerate with `firmware/tools/make_color_prints.py`.

## Protocol (per board, 0–9)

OV3660 build, in the monitor: type the board number, put the TEMPLATE sheet under
the camera and type `t`, then the TEST sheet and type `c`.

Phone build:
1. Keep the monitor running on the PC (it records every result).
2. iPhone: Settings → Wi-Fi → join **PCB-S3**, password **pcbdemo123**
   (iOS says "no internet"; stay joined). If the board resets, rejoin.
3. Safari: open **http://192.168.4.1** (reload it after a reset).
4. Pick the board, tap **1. TEMPLATE** and photograph the template sheet,
   then **2. TEST** and the test sheet. The page shows OK / FAILED and
   each model's defects found and false alarms.

Photo tips: one sheet fills the photo, centred, all 4 corner squares in view,
straight down, even light with no lamp off to one side and no phone shadow,
same light for TEMPLATE and TEST. Above ~10 % "pixels differ" in the log, retake.

After the boards, type `a` in the monitor: every model on the stored (no camera)
boards, with latency and memory.

## How a photo is processed on the chip

1. Find the 4 corner squares; a perspective transform maps the board between them
   to 640 × 640 (everything outside the squares is ignored).
2. Copper / no-copper per pixel from red and green levels fitted to the template.
3. Shift search and per-tile local refinement against the template.
4. Gate (XOR count per tile) → int8 classifier on the flagged tiles → defects.

Every model runs on the same photo, and again on the stored board from flash, so
camera-limited and ideal input are side by side.

## Where the results go (repo root)

| Path | Contents |
|---|---|
| `live/pcb_log.txt` | Full serial log, appended every session |
| `live/results/results.jsonl` | One record per result (`live_capture`, `template_capture`, `bench_summary`, `energy_run`, `session`); phone records have `"source": "phone"` |
| `live/results/<kind>*.csv` | The same records as spreadsheets |
| `live/captures/phone_board*_template/test_*.jpg` | Phone photos exactly as the chip got them |
| `live/captures/board*_{live,stored,camtemplate,compare,demo}_*.png` | The aligned board the chip saw, next to the stored one |

Build the table: `python eval/ablation_table.py` → `live/results/ablation_table.md` and
`.csv` (columns for stored, OV3660 and phone).

## PC replay and simulation

- `tests/live_color_harness.cpp`: the chip's color path (`main/live.cpp`) compiled for
  the PC (`g++ -O2 -std=c++17 -Ifirmware/pcb_bench/main tests/live_color_harness.cpp firmware/pcb_bench/main/live.cpp`).
- `tests/sim_color_live.py`: simulated camera shots of the print sheets.
- `tests/sim_phone_page.py`: a portrait phone photo with both sheets on the page.
