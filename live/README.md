# live/ — everything the board and the demo produce

`firmware/tools/monitor.py` (started by `flash_pku.ps1` or `monitor_pku.ps1`) writes here:

| Path | What |
| --- | --- |
| `results/results.jsonl` | one record per result (live test, template capture, benchmark, energy) |
| `results/<kind>*.csv` | the same records as spreadsheets |
| `captures/` | photos and the aligned boards the chip saw |
| `pcb_log.txt` | full serial log |
| `prints/pku_ablation/` | color print sheets (60/70 mm) and answer keys for the ablation boards |
| `prints/pku_full/` | full-board sheets (boards 06 and 11, Letter and 11x17) and answer keys: `firmware/pcb_bench/FULL_BOARD.md` |
| `prints/custom/` | sheets for any PCB, from `firmware/tools/make_custom_sheet.py` |
| `prints/pku_demo/` | output of `firmware/tools/make_color_prints.py` (default) |
| `archive/2026-12-03/` | the Dec 2–3 trial runs, kept out of the way of new results |

## Photo ablation (each board photographed several times)

1. Flash the ablation build: `.\firmware\pcb_bench\flash_pku.ps1 -Dataset pku_ablation -Phone`
   (drop `-Phone` to use the OV3660). Every photo is scored by all five int8 models.
2. For each board: capture the template, then test it the planned number of times.
3. Build the table: `python eval/ablation_table.py` → `live/results/ablation_table.md` + `.csv`.
   Use `--since "YYYY-MM-DD HH:MM:SS"` to leave out earlier test shots.

Runbook with all commands: [`firmware/pcb_bench/LIVE_DEMO.md`](../firmware/pcb_bench/LIVE_DEMO.md).
