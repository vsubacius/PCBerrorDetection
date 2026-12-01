"""Score a run's int8 (ESP-PPQ) model on a fold and pick int8 thresholds.

The firmware compares raw int8 logits against per-class thresholds, so the
thresholds must be chosen on the *int8* outputs, not the float ones. This
re-runs the exact PTQ recipe of ``export/to_espdl.py`` (same ONNX, same
training-fold calibration tiles, percentile calibration), scores every tile of
the fold through ESP-PPQ's executor, and applies the same threshold rule as
``eval/evaluate_run.py`` (target clean-board false-alarm rate).

Writes ``<run>/eval_<fold>_int8.json`` with a ``float32`` and an ``int8`` block,
the format ``runs/input_C_s0/eval_val_int8.json`` already uses.

Usage::

    python export/int8_eval.py --run runs_pku/defect_kd_s0 \\
        --onnx firmware/pcb_bench/models/pku/student_c2.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for sub in ("training", "data", "eval", "export"):
    sys.path.insert(0, str(_REPO / sub))

from evaluate_run import evaluate_run, imbalance_diagnostics  # noqa: E402
from metrics import (  # noqa: E402
    CLASS_ORDER,
    BoardPrediction,
    choose_thresholds_for_false_alarm_rate,
    evaluate_clean_boards,
    evaluate_defects,
    reachability_ceiling,
    tile_average_precision,
)
from tile_dataset import TileData  # noqa: E402
from to_espdl import calibration_batches  # noqa: E402
from train import TrainConfig  # noqa: E402


def int8_executor(onnx_path: Path, npz: str, rep: str):
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor import TorchExecutor

    ch = 2 if rep in "BC" else 1
    calib = calibration_batches(npz, ch, steps=32, seed=0, representation=rep)
    setting = QuantizationSettingFactory.espdl_setting(8)
    setting.quantize_activation_setting.calib_algorithm = "percentile"
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(Path(tempfile.gettempdir()) / "int8_eval.espdl"),
        calib_dataloader=calib, calib_steps=len(calib),
        input_shape=[1, ch, 160, 160], target="esp32s3", quant_type="w8a8",
        setting=setting, collate_fn=lambda b: b, device="cpu",
        error_report=False, export_test_values=False, verbose=0,
    )
    return TorchExecutor(graph, device="cpu")


def score_int8(ex, data: TileData, rep: str, clean: bool):
    out = []
    for i in range(len(data)):
        if clean:
            saved = data.test[i]
            data.test[i] = data.temp[i]
        x, _, _ = data.tiles(i, rep, None)
        if clean:
            data.test[i] = saved
        x = x.astype(np.float32)
        out.append(np.concatenate([
            ex.forward(inputs=torch.from_numpy(x[t:t + 1]))[0].detach().numpy()
            for t in range(len(x))]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--fold", default="val")
    ap.add_argument("--target-fa", type=float, default=0.05)
    args = ap.parse_args()

    run = Path(args.run)
    config = TrainConfig.load(run / "config.json")
    rep = config.representation
    result = {"float32": evaluate_run(run, args.fold, args.target_fa)}
    result["float32"].pop("_defect_report", None)

    data = TileData.load(config.npz, args.fold)
    ex = int8_executor(Path(args.onnx), config.npz, rep)
    defective = score_int8(ex, data, rep, clean=False)
    clean = score_int8(ex, data, rep, clean=True)

    per_class_ap, macro_ap = tile_average_precision(
        np.concatenate(defective), data.y.reshape(-1, len(CLASS_ORDER)),
        data.ignore.reshape(-1, len(CLASS_ORDER)).astype(bool))
    clean_preds = [BoardPrediction(scores=s) for s in clean]
    thresholds = choose_thresholds_for_false_alarm_rate(
        clean_preds, data.grid, args.target_fa)
    d = evaluate_defects(
        data.boxes, [BoardPrediction(scores=s) for s in defective], data.grid,
        thresholds, labels_per_board=[(data.y[i], data.ignore[i])
                                      for i in range(len(data))])
    c = evaluate_clean_boards(clean_preds, data.grid, thresholds)
    ceiling, reachable, total = reachability_ceiling(data.boxes, data.grid)
    result["int8"] = {
        "run_id": config.run_id, "fold": args.fold,
        "precision_mode": "int8 (PC, ESP-PPQ w8a8 percentile)",
        "target_board_false_alarm_rate": args.target_fa,
        "thresholds_logit": [float(t) for t in thresholds],
        "macro_ap": macro_ap,
        "per_class_ap": {n: (None if np.isnan(v) else float(v))
                         for n, v in zip(CLASS_ORDER, per_class_ap)},
        "reachability_ceiling": ceiling,
        "defects_unreachable": total - reachable,
        "defect_recall": d.recall, "defect_precision": d.precision,
        "n_defects": d.n_defects, "n_found": d.n_found,
        "clean_board_false_alarm_rate": c.board_false_alarm_rate,
        "clean_tile_false_alarm_rate": c.tile_false_alarm_rate,
        "imbalance": imbalance_diagnostics(defective, data),
    }
    out = run / f"eval_{args.fold}_int8.json"
    out.write_text(json.dumps(result, indent=2))
    for k in ("float32", "int8"):
        r = result[k]
        print(f"{k:>7}: macro AP {r['macro_ap']:.3f}  recall {r['defect_recall']:.3f}  "
              f"precision {r['defect_precision']:.3f}  clean-board FA "
              f"{r['clean_board_false_alarm_rate']:.3f}")
    print("int8 thresholds:", json.dumps([round(t, 4) for t in result["int8"]["thresholds_logit"]]))
    print("wrote", out)


if __name__ == "__main__":
    main()
