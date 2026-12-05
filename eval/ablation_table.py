"""Build the on-device ablation table from the S3's result records.

Reads live/results/results.jsonl (written by firmware/tools/monitor.py) from the
ablation build (PCB_DATASET=pku_ablation):

* ``live_capture`` records: one per model per camera photo ('c'). The latest
  photo of each board counts.
* ``bench_summary`` records: the stored-image benchmark on the chip ('a' or 'b'),
  no camera. The latest run of each model counts.
* ``energy_run`` records ('e'), if any, for tiles per second.

and the PC numbers of each run (runs_pku/<run>/metrics.json, eval_val_int8.json).

    python eval/ablation_table.py                 # writes live/results/ablation_table.md + .csv
    python eval/ablation_table.py --since "2026-12-02 18:00"

Rows: the full system, the full system with the gate off (gate ablation), then
one row per model ablation. A row uses the gate when the system it stands for
does (the naive baseline does not).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# variant key on the chip -> (row label, run folder, input, KD)
VARIANTS = {
    "full": ("Ours: gate + defect-aware KD", "defect_kd_s0", "C", "defect-aware"),
    "hinton_kd": ("Gate + Hinton KD (prior method)", "hinton_kd_s0", "C", "Hinton"),
    "no_kd": ("Gate + no KD", "input_C_s0", "C", "none"),
    "input_b": ("Gate + no KD, input B", "input_B_s0", "B", "none"),
    "baseline": ("Naive baseline (input A, no gate, no KD)", "control_s0", "A", "none"),
}


def load_records(path: Path, since: str | None) -> list[dict]:
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if since and r.get("pc_time", "") < since:
            continue
        recs.append(r)
    return recs


def pc_numbers(run: str) -> dict:
    out = {"float_ap": None, "int8_ap": None, "int8_recall": None}
    d = REPO / "runs_pku" / run
    for name in ("metrics.json",):
        p = d / name
        if p.exists():
            m = json.loads(p.read_text())
            out["float_ap"] = m.get("best_val_macro_ap", m.get("val_macro_ap"))
    summ = {}
    for s in ("summary_kd.json", "summary_input_ablation.json"):
        p = REPO / "runs_pku" / s
        if p.exists():
            summ.update(json.loads(p.read_text()))
    if run in summ:
        out["float_ap"] = summ[run]["best_val_macro_ap"]
    p = d / "eval_val_int8.json"
    if p.exists():
        e = json.loads(p.read_text())["int8"]
        out["int8_ap"] = e["macro_ap"]
        out["int8_recall"] = e["defect_recall"]
    return out


def fmt(v, spec="{:.3f}"):
    return "-" if v is None else spec.format(v)


def cam_stats(caps: list[dict], g: str, use_gate: bool) -> dict | None:
    if not caps:
        return None
    return {
        "boards": len(caps),
        "defects": sum(r["defects"] for r in caps),
        "found": sum(r[f"{g}_found"] for r in caps),
        "fp": sum(r[f"{g}_fp"] for r in caps),
        "clean_alarm": sum(1 for r in caps if r["clean"] and r[f"{g}_fp"] > 0),
        "clean": sum(1 for r in caps if r["clean"]),
        "px_err": sum(r["pixel_error_pct"] for r in caps) / len(caps),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "live/results/results.jsonl"))
    ap.add_argument("--since", default=None, help="ignore records before this pc_time")
    ap.add_argument("--out", default=str(REPO / "live/results/ablation_table"))
    args = ap.parse_args()

    recs = load_records(Path(args.results), args.since)
    live: dict[tuple[str, int], dict] = {}     # OV3660 photos
    phone: dict[tuple[str, int], dict] = {}    # iPhone photos over Wi-Fi ("better camera")
    bench: dict[str, dict] = {}
    energy: dict[str, dict] = {}
    for r in recs:                       # file order = time order; later wins
        v = r.get("variant")
        if v is None:
            continue
        if r.get("kind") == "live_capture":
            src = phone if r.get("source") == "phone" else live
            src[(v, int(r["board_index"]))] = r
        elif r.get("kind") == "bench_summary":
            bench[v] = r
        elif r.get("kind") == "energy_run":
            energy[v] = r

    rows = []
    order = [("full", True), ("full", False)] + [(k, None) for k in VARIANTS if k != "full"]
    for key, gate in order:
        label, run, rep, kd = VARIANTS[key]
        use_gate = (key != "baseline") if gate is None else gate
        if key == "full" and gate is False:
            label = "Ours with the gate OFF (gate ablation)"
        g = "gate_on" if use_gate else "live"
        ph = cam_stats([r for (v, _), r in sorted(phone.items()) if v == key], g, use_gate)
        caps = [r for (v, _), r in sorted(live.items()) if v == key]
        cam = {
            "boards": len(caps),
            "defects": sum(r["defects"] for r in caps),
            "found": sum(r[f"{g}_found"] for r in caps),
            "fp": sum(r[f"{g}_fp"] for r in caps),
            "clean_alarm": sum(1 for r in caps if r["clean"] and r[f"{g}_fp"] > 0),
            "clean": sum(1 for r in caps if r["clean"]),
            "stored_found": sum(r["stored_found"] for r in caps),
            "stored_fp": sum(r["stored_fp"] for r in caps),
            "ms": (sum(r["gate_on_ms" if use_gate else "gate_off_ms"] for r in caps) / len(caps))
            if caps else None,
            "tiles": (sum(r["gate_on_tiles_run"] if use_gate else 25 for r in caps) / len(caps))
            if caps else None,
            "px_err": (sum(r["pixel_error_pct"] for r in caps) / len(caps)) if caps else None,
        }
        b = bench.get(key)
        p = "on" if use_gate else "off"
        st = {}
        if b:
            st = {
                "found": b[f"{p}_found"], "defects": b["defects"], "fp": b[f"{p}_fp"],
                "clean_alarm": b[f"{p}_clean_boards_with_alarm"], "clean": b["clean_boards"],
                "ms": b[f"{p}_ms_per_board"], "infer": b[f"{p}_infer_ms_per_tile"],
                "tiles": b[f"{p}_tiles_run"] / max(1, b["boards"]),
                "flash_kb": b["model_flash_bytes"] / 1024,
                "sram_kb": b["sram_peak_used_bytes"] / 1024,
                "psram_kb": b["psram_peak_used_bytes"] / 1024,
            }
        pc = pc_numbers(run)
        e = energy.get(key)
        rows.append({
            "system": label, "input": rep, "kd": kd, "gate": "on" if use_gate else "off",
            "pc_float_val_ap": fmt(pc["float_ap"]), "pc_int8_val_ap": fmt(pc["int8_ap"]),
            "pc_int8_val_recall": fmt(pc["int8_recall"]),
            "chip_stored_found": f"{st['found']}/{st['defects']}" if st else "-",
            "chip_stored_fp": st.get("fp", "-"),
            "chip_stored_clean_alarms": f"{st['clean_alarm']}/{st['clean']}" if st else "-",
            "camera_found": f"{cam['found']}/{cam['defects']}" if caps else "-",
            "camera_fp": cam["fp"] if caps else "-",
            "camera_clean_alarms": f"{cam['clean_alarm']}/{cam['clean']}" if caps else "-",
            "camera_boards": cam["boards"],
            "phone_found": f"{ph['found']}/{ph['defects']}" if ph else "-",
            "phone_fp": ph["fp"] if ph else "-",
            "phone_clean_alarms": f"{ph['clean_alarm']}/{ph['clean']}" if ph else "-",
            "phone_boards": ph["boards"] if ph else 0,
            "phone_px_err_pct": fmt(ph["px_err"], "{:.1f}") if ph else "-",
            "camera_px_err_pct": fmt(cam["px_err"], "{:.1f}"),
            "tiles_run_per_board": fmt(st.get("tiles", cam["tiles"]), "{:.1f}"),
            "ms_per_board": fmt(st.get("ms", cam["ms"]), "{:.0f}"),
            "infer_ms_per_tile": fmt(st.get("infer"), "{:.1f}"),
            "model_flash_kb": fmt(st.get("flash_kb"), "{:.0f}"),
            "sram_peak_kb": fmt(st.get("sram_kb"), "{:.0f}"),
            "psram_peak_kb": fmt(st.get("psram_kb"), "{:.0f}"),
            "tiles_per_s_energy_test": fmt(e["tiles_per_s"], "{:.1f}") if e else "-",
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = [("system", "System"), ("input", "Input"), ("gate", "Gate"),
            ("pc_float_val_ap", "PC float AP (val)"), ("pc_int8_val_ap", "PC int8 AP (val)"),
            ("chip_stored_found", "Chip, stored: found"), ("chip_stored_fp", "FP"),
            ("chip_stored_clean_alarms", "clean alarms"),
            ("camera_found", "Chip, camera: found"), ("camera_fp", "FP"),
            ("camera_clean_alarms", "clean alarms"),
            ("phone_found", "Chip, phone: found"), ("phone_fp", "FP"),
            ("phone_clean_alarms", "clean alarms"),
            ("tiles_run_per_board", "Tiles run/board"), ("ms_per_board", "ms/board"),
            ("infer_ms_per_tile", "ms/tile"), ("model_flash_kb", "Flash KB"),
            ("sram_peak_kb", "SRAM KB"), ("psram_peak_kb", "PSRAM KB")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c[0]]) for c in cols) + " |")
    n_photos = len({b for (_, b) in live})
    n_phone = len({b for (_, b) in phone})
    notes = [
        "",
        f"Camera: {n_photos} boards photographed (latest photo per board); every model ran on "
        "the same photo. Stored: the same boards from flash, no camera ('a').",
        f"Phone: {n_phone} boards photographed with an iPhone and sent over Wi-Fi to the same "
        "pipeline on the chip (a better-camera ablation; the OV3660 stays the main result).",
        "found = defects found / defects present; FP = (tile, class) false alarms; clean alarms "
        "= clean boards with any alarm. ms/board and tiles from the stored-image benchmark "
        "when it ran, else from the photos.",
        "PC AP: validation fold, float and int8 (ESP-PPQ w8a8), thresholds at 5% clean-board "
        "false alarms on validation. Boards 0-9 are held-out test board 06.",
    ]
    md = "\n".join(lines + notes) + "\n"
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out.with_suffix('.md')} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
