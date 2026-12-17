# PCB Defect Detection on an ESP32-S3

A **reference-guided, gated tile cascade with defect-aware distillation** for bare-PCB
inspection on a microcontroller. Course project for ECE 690OD (On-Device ML, UMass Amherst,
Fall 2026). Target hardware: Seeed XIAO ESP32-S3 Sense (ESP32-S3, 8 MB PSRAM, 8 MB flash).

By Joshua Dai, Vytas Subacius and Sze Nga Wong. The full write-up is the
[final report](paper/ECE690D_Final_Report.pdf).

![Three stages on one board: the phone photo, the binary copper mask, and the difference from the template with flagged tiles boxed](docs/pipeline.png)

*From left: the phone photo, the copper mask after warping and alignment, and the difference from the
known-good template with the flagged tiles boxed.*

**In short:** giving the network a known-good reference is what makes this work (macro AP 0.16 to 0.85).
The gate cuts classification from 539 to 169 ms per stored board. On phone photos of unseen boards the
system finds 29 of 37 defects, but false alarms rise about sevenfold, mostly from glare and misalignment.

## How it works

1. A test board and its defect-free template are binarized and aligned, then cut into a 5×5
   grid of 160×160 tiles with stride 120 (40 px overlap).
2. **Stage 1, gate.** A classical gate counts the pixels of `erode3x3(XOR(test, template))`.
   Tiles with 5 or fewer surviving pixels match their template and exit early.
3. **Stage 2, classifier.** A 61K-parameter depthwise-separable int8 CNN runs only on the
   tiles that pass the gate. It takes the test tile and the XOR tile (input C, 2 channels) and
   gives 6 sigmoid outputs, one per defect class.
4. The tile results are merged into a list of (defect class, tile location).

The student is trained with a **defect-aware distillation loss** (the project's own
contribution, `training/losses.py`):

```
L = Σ_tiles  w(tile) · [ BCE(σ(z_s), y) + λ · BCE(σ(z_s/T), σ(z_t/T)) ]
```

`w = 1` for clean tiles and `α > 1` for defect tiles. With `w = 1` everywhere it reduces to
plain Hinton knowledge distillation, which is the prior-method comparison. The teacher is a
ResNet-18 adapted to 2-channel input.

## Results

### PC, PKU-Market-PCB validation fold (float32, mean ± sample std over 3 seeds)

| model | input | macro AP |
| --- | --- | --- |
| student, no reference (naive baseline) | A: test only | 0.157 ± 0.041 |
| student | B: test + template | 0.818 ± 0.032 |
| student | C: test + XOR | 0.850 ± 0.023 |
| student + Hinton KD | C | 0.909 ± 0.012 |
| student + defect-aware KD (ours) | C | 0.908 ± 0.011 |
| ResNet-18 teacher | C | 0.971 ± 0.003 |

Source: `runs_pku/summary_*.json`. A reference image is the largest single gain. Both
distillation losses add about 6 points over the student alone; on validation AP the
defect-aware loss ties Hinton KD.

### On the chip (XIAO ESP32-S3, 240 MHz, int8, 10 stored PKU test boards)

These boards are stored in flash and already aligned, so this is the best case for the gate.
Source: `live/results/bench_summary.csv`.

| | gate off | gate on |
| --- | --- | --- |
| latency per board (defect-aware KD student) | 539 ms | 169 ms (3.2× faster) |
| tiles sent to Stage 2 (of 250) | 250 | 15 |
| defect recall (10 / 11 defects) | 0.91 | 0.91 |

* Chip vs. PC int8, our model: **0 of 1,500** decisions differ (10 boards × 25 tiles × 6 classes).
* Classifier: 18.4 ms per tile. Model in flash: 131,888 bytes (129 KiB). All five ablation
  models together: 633,648 bytes.
* Peak internal SRAM: 187,276 bytes (183 KiB) in this benchmark, and up to 209,128 bytes
  (204 KiB) in the phone-photo build (`live/results/full_region.csv`).
* Rows for every model (baseline, input B, no KD, Hinton KD, ours) are in the same CSV.

Photo tests on printed color PKU boards (phone camera → Wi-Fi → chip) are in
`live/results/` and described in [`firmware/pcb_bench/LIVE_DEMO.md`](firmware/pcb_bench/LIVE_DEMO.md)
and [`firmware/pcb_bench/FULL_BOARD.md`](firmware/pcb_bench/FULL_BOARD.md).

The full write-up is the final report, [`paper/ECE690D_Final_Report.pdf`](paper/ECE690D_Final_Report.pdf).
The earlier DeepPCB phase (tile-grid choice, gate analysis, input ablation) is documented in
[`docs/RESULTS.md`](docs/RESULTS.md).

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests -q                         # no hardware or dataset needed for most tests
```

Build the tile dataset and train:

```bash
python data/pku.py --download --convert            # PKU photos -> aligned binary pairs
python data/build_tiles.py --dataset pku --split-by board
python training/run_matrix.py --set input_ablation --out-dir runs_pku \
    --npz data/tiles_pku/pku_tiles_t160_s120.npz
```

The teachers and KD runs need a GPU. Open
[`notebooks/04_train_matrix_pku.ipynb`](notebooks/04_train_matrix_pku.ipynb) in Colab from
GitHub to run the whole matrix.

Export to ESP-DL (int8) and check accuracy on the PC:

```bash
python export/to_espdl.py --in-channels 2 --representation C --weights <run>/best.pt \
    --npz data/tiles_pku/pku_tiles_t160_s120.npz --espdl
python export/int8_eval.py --run runs_pku/defect_kd_s0 --onnx export/artifacts/student_c2.onnx
```

Flash and run on the board (Windows, ESP-IDF v5.4.2):

```powershell
powershell -ExecutionPolicy Bypass -File firmware\pcb_bench\setup_windows.ps1   # once per PC
.\firmware\pcb_bench\flash_pku.ps1 -Dataset pku_ablation -Phone
```

See [`firmware/pcb_bench/LIVE_DEMO.md`](firmware/pcb_bench/LIVE_DEMO.md) for every build and
the demo walkthrough.

## Repository layout

```
data/       download, binarization, tiling, labelling, dataset loaders (DeepPCB + PKU)
training/   student and teacher models, losses (incl. defect-aware KD), train loop, run matrix
export/     ONNX + ESP-PPQ -> .espdl, int8 evaluation
firmware/   ESP-IDF app for the XIAO ESP32-S3 (pcb_bench/) and its PC tools (tools/)
eval/       metrics, gate analysis, ablation table, figures
notebooks/  Colab notebooks (01 tiles, 02-04 teachers and training matrix)
tests/      pytest suite and C++ parity harnesses
tools/      PKU dataset inspection scripts
runs/       DeepPCB training runs (config, metrics, best.pt)
runs_pku/   PKU training runs (the models in the on-chip ablation)
docs/       measured results and dataset reports
live/       everything the board produces: results/, captures/, prints/
dashboard/  local browser dashboard for USB camera preview, serial logs and timing runs
paper/      final report (PDF)
```

`training/`, `export/`, `firmware/`, `eval/`, `live/` and `dashboard/` each have a README with details.

## Local USB dashboard

The [PCB Lab dashboard](dashboard/README.md) is a local browser interface for USB camera
preview, serial logs, timing runs and CSV/JSON exports. It has its own small set of
dependencies and needs no training setup.

## Datasets

* **PKU-Market-PCB** (main dataset): color photos of 10 bare boards with 6 synthetic defect
  classes. Converted to DeepPCB-format binary pairs by `data/pku.py`. Split by board.
  See [`docs/PKU_STEP1_REPORT.md`](docs/PKU_STEP1_REPORT.md) and
  [`docs/PKU_STEP2_REPORT.md`](docs/PKU_STEP2_REPORT.md).
* **DeepPCB** ([tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)): 1,500
  aligned binary 640×640 pairs, 6 defect classes. Used in the first phase.

Neither dataset is committed. Both are for research use only.

## Evaluation metric

A defect counts as **found** if a tile that holds at least 70% of its area predicts its class
above threshold. This is the same rule that labels the tiles, so the metric measures the
model, not the tile grid. See [`eval/README.md`](eval/README.md).
