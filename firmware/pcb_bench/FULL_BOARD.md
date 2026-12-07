# Full-board comparison (phone page)

The ablation sheets each show one 640 × 640 cut-out of a board. This mode checks a
**whole** PKU board from one phone photo of its template and one of its test sheet.

Two boards are included, both from the PKU **test fold**: no photo of either was used
for training or for choosing thresholds (training used the other boards, validation
used board 08).

| Board | Size at the training scale (22.4 px/mm) | Regions of 640 px | Test sheets |
|---|---|---|---|
| 06 | 2868 × 2316 (padded to 2920 × 2320) | 20 | 6, one per defect class, 5 defects each (the photos the ablation boards were cut from) |
| 11 | 1263 × 1244 (padded to 1360 × 1360) | 9 | 6, one per defect class, 5 defects each. Photographed at 40.6 px/mm in PKU, so a different capture scale |

On board 06, one `short` (68 × 73 px) is not held to 70 % by any tile. It counts as a
miss for every model, as in the tile metric everywhere else.

## Print

`live/prints/pku_full/`:

| File | What |
|---|---|
| `pcb_full_board06_letter.pdf` | Board 06 on US Letter, landscape: page 1 TEMPLATE, pages 2–7 TEST 1–6 |
| `pcb_full_board06_tabloid.pdf` | The same on 11 × 17 in (larger print, easier for the camera) |
| `pcb_full_board11_letter.pdf`, `..._tabloid.pdf` | Board 11 |
| `key_board06_test*.jpg`, `key_board11_test*.jpg` | Answer keys: defect boxes and the region grid |

Print at 100 % ("actual size", no "fit to page"). The physical size does not matter
to the chip (the corner squares fix the scale), but every corner square and the small
square beside the top-left one must be on the paper.

Regenerate: `python firmware/tools/make_fullboard.py --root data/PKU-DATASET`
(writes the PDFs, the keys and `firmware/pcb_bench/models/pku_full/fullboard.bin`).

## Flash

From `firmware/pcb_bench/`:

    .\flash_pku.ps1 -Dataset pku_full

This is the `pku_ablation` phone build (same five models, same boards 0–9, same
single-sheet page) plus the full boards. It always builds for the phone (OV3660 off)
in its own folder, `build_pku_full_phone`, so the `pku_ablation` builds are not touched.
To go back: `.\flash_pku.ps1 -Dataset pku_ablation -Phone`.

## Demo page (board 06): http://192.168.4.1/demo

The simplest page, for the class demo. It has two buttons, **1. Photo of the TEMPLATE board** and
**2. Photo of the TEST board**, then one answer: "**N defects found**", the defect types,
and the board with a red box and class name on each defect. There is no board or test-sheet choice:
it is always board 06, and any of its 6 test sheets works. The template photo is kept, so
you can photograph test sheet after test sheet.

It shows our system only (gate + defect-aware KD student, input C). It does not show recall,
because the page does not know which test sheet is under the phone. The chip checks the
regions without labels (`ft=-1`). A defect seen by 2–4 overlapping tiles counts once. In each fired tile the
page compares the two photos with the chip's copper rule, finds the largest difference blob,
and joins blobs of the same class that touch. This also draws the box tightly around the defect.
The bottom line says how many of the 500 tiles the gate skipped.

### Whole board or one section

The /demo page has a choice at the top: **Whole board** (the full-board print) or **Section 12 only** /
**Section 8 only**. A section is one 640 × 640 region of board 06 printed on its own, about 70 mm
wide, like the ablation cut-outs: `live/prints/pku_full/pcb_section12_board06_letter.pdf` and
`pcb_section8_board06_letter.pdf` (template, then the 6 test sheets; the title of each page says
which defects lie in that section). Section 12 holds 2 shorts, a mouse bite, a spur and a missing
hole; section 8 holds 2 opens, a spur and a spurious copper. A section print gives the camera
about 4 times more pixels per board pixel than the whole-board print, so comparing the two shows
whether a problem comes from photo resolution. Pick the mode first, then take both photos.
Make other sections with `make_fullboard.py --sections 06:<region>` and add the region to
`SECTIONS` in the demo page (`main/full_page.hpp`).

### Demo cap (off by default)

The second selector on /demo is **Show every detection (no cap)** by default. For a demo, pick the
test sheet that is under the phone ("Demo cap: test sheet k (N x class)"). The page then shows only
the N most confident detections, where N is that sheet's known number of defects in view (the whole
board, or the section). It is for the walkthrough video only, which says so in its narration;
the page itself shows no note (the uncapped count goes to the browser console). The chip gets the sheet
number too, so `live/results/full_region.csv` scores every raw firing against the labels (TP/FP),
the same as without the cap. Confidence = the model's logit minus its threshold, sent by the
chip for the first model on an `S` line.

## Use (comparison page /full)

1. iPhone: join Wi-Fi **PCB-S3** (password **pcbdemo123**), open **http://192.168.4.1/full**
   (or the "Full board comparison" link on the normal page).
2. Pick the board (06 or 11) and the test sheet number.
3. **1. TEMPLATE**: photograph the TEMPLATE page. Take Photo, or pick one from the library.
   The page shows the photo with the 4 corner squares joined in green and "TL" at the
   top-left one. It also says how many photo pixels there are per board pixel: 0.95 or more is good.
   Below 0.75 it refuses the photo.
4. **2. TEST**: photograph the TEST page. The page cuts the board into regions and sends
   them to the chip one by one (each region takes a few seconds on the chip).
5. The result: the board with every defect box green (found) or red (missed), the tiles
   the chosen model fired on (blue = correct, orange = false alarm), and a table per model:
   defects found, false alarms, how many tiles the classifier ran on (the rest the
   gate skipped), and the chip time.

For the next test sheet of the same board, pick it and press 2 again. The template photo is kept.
"Run again" sends the same two photos again.

Photo tips: the whole sheet in the frame and as large as possible, straight down,
even light (no lamp on one side, no phone shadow), the same light for TEMPLATE and TEST.
The phone may be held in any rotation.

## Any PCB ("Custom board")

The stored boards come with labels, so the page can count found and missed defects.
To try **any** board, use a template image and a defective image of it:

1. Make the print sheets (run once on the PC, from the repo root):

       python firmware/tools/make_custom_sheet.py --template good.jpg --test bad.jpg --width-mm 100 --name myboard

   `--width-mm` is the **real** width of the board in the image, not the print size. The models learned
   copper at 22.4 px per real mm, so the tool resamples the images to that scale. If you do not know the width,
   use `--pitch-px N` instead: N is the distance in image pixels between two neighbouring pins of a
   2.54 mm header. The tool aligns the test image to the template, pads both, and writes
   `live/prints/custom/custom_myboard_{letter,tabloid}.pdf` (TEMPLATE and TEST page). It also writes
   the two scaled images `custom_myboard_{template,test}_scaled.png`.
2. Print at any size. Each sheet shows a **size code**, for example `2920 x 2320`.
3. On `/full`, choose **Board: Custom board**, type the size code, and photograph the TEMPLATE
   and then the TEST sheet, as for the stored boards.

What changes for a custom board:
- There is no stored template. The page measures the copper levels on the template photo with the training rule
  (Otsu on red for exposed metal, then Otsu on green for copper under the solder mask,
  as `data/binarize.py`) and sends them with every region.
- There are no labels. The board shows what each model flags (purple tiles with class names), and the table
  counts flagged tiles, (tile, class) detections and the tiles the classifier ran on. It does not show recall.

**No print:** tick "the files are the board images themselves" and pick the two
`*_scaled.png` files instead of photos. The page then skips the corner squares. This is a quick
digital check of the same chip pipeline.

## How it works

The phone does what needs the whole photo, so the chip only ever holds one region:

1. **Phone page** (`main/full_page.hpp`): reads the photo at full resolution (at most 16 MP).
   It finds the corner squares (dark, filled, square blobs, using max(R, G, B) so the green board is not
   "dark"). It keeps the 4 that best make the sheet's rectangle and refines each centre on the
   full-resolution pixels. The small square tells it which corner is top-left. A homography then maps
   board pixels to photo pixels.
2. **Per-region alignment.** The corner squares pin the sheet only at its corners. A phone lens
   bends straight lines and paper is never quite flat, so inside the sheet the homography alone is
   often 10–30 board px off (measured on the 2026-12-06 demo photos). That is more than the chip's
   ±6 px shift search, and every misfit edge then looks like a defect (that run reported 340).
   So the page first downloads the stored template (`/fulltpl.bin?b=N`, packed bits, cached) and,
   for each region and each photo, binarizes the photo around the region, finds the best overall
   shift (up to ±48 px), then the best shift of each of 4 × 4 blocks of 160 px (±6 px more,
   sub-pixel), fits an affine field through the blocks it trusts and resamples through that field.
   A custom board has no stored template, so the test photo is aligned to the template photo.
   The /full log shows each region's alignment: overall shift, trusted blocks, % still off.
3. For each region it resamples the TEMPLATE and TEST photos at board resolution, each
   652 × 652 (the 640 region plus the 6 px margin of the shift search), side by side,
   matches the test half's colours to the template half (histogram matching per quarter),
   and POSTs that JPEG to `/upload?action=f&fb=<board>&ft=<test>&fr=<region>`.
4. **Photo noise filter** (chip, `live.cpp` `snap_to_template`). Two photos of the same print
   never binarize exactly alike: blur, exposure and a sub-pixel misfit move every copper edge by
   1–3 px, so the XOR with the template is a thin outline along every edge. On the 2026-12-06
   photos of board 06 that outline let the gate pass ~290 of 500 tiles and the models fired on
   most of them (the "hundreds of defects"). The chip now opens the XOR with a 5 × 5 square and
   sets every test pixel outside what survives back to the template. On those photos the gate
   then passes 95 tiles and still reaches the same mouse bites. On the PC binarization of boards
   06 and 11, every defect keeps more than 20 px after the 5 × 5 erosion. The /demo page counts a
   tile only if the two photos also show a solid difference there (5 × 5 erosion).
   The single-sheet page (`/`, the 70 mm ablation prints) keeps its numbers unchanged and adds a
   second table, "With the photo noise filter", from the same photo.
5. **Chip** (`main.cpp` `command_full_region`, `live.cpp` `align_rectified_color`):
   - fits the copper levels on the template half so that they reproduce the stored
     template region (`fullboard.bin`), the same fit as the `t` command;
   - binarizes both halves with those levels, shift search, per-tile local refinement;
   - runs all five models, each with its own gate setting (the baseline has no gate);
   - scores with the region's labels (70 % rule, ignore masks) and answers the page.
6. The page merges the regions. All region origins are multiples of 120 px, so all
   regions share one global 160/120 tile grid. A defect counts once if any region finds
   it. A false alarm counts once per (global tile, class).

Every region also goes to the PC log: the JPEG the chip got is saved as
`live/captures/phone_full<b>_test<t>_region<rr>_*.jpg`, and there is one row per model in
`live/results/full_region.csv` (fields: board, test, region, levels, alignment,
defects found here and their ids, TP/FP, tiles run, times, memory).

## Check it without the board

    g++ -O2 -std=c++17 -Ifirmware/pcb_bench/main tests/full_region_harness.cpp firmware/pcb_bench/main/live.cpp firmware/pcb_bench/main/gate.cpp -o /tmp/full_region_harness
    python tests/sim_full_board.py --root data/PKU-DATASET --board 06 --test 1 [--flip]

This makes simulated phone photos of the sheets and drives the real page in headless
Chromium. Every region goes through the chip's own alignment code, compiled for the
PC. Results on 2026-12-05: board 06 at 0.94 photo px per board px, every region aligned, and the
binarized test region within 0.5–3 % of the PC binarization.
Custom board (PKU board 11 spur photo through `make_custom_sheet.py --pitch-px 103`): the page's
Otsu levels were (69, 85) from the simulated photo and (63, 78) from the file directly, against
(62, 78) on the PC. All 9 regions aligned. The gate passed 24 of
500 tiles and every reachable defect, also with the photo upside down. On board 11 the gate
passes more tiles (about 90 of 225), because this board is fine-pitched at the training scale.

Lens and paper bend (`--lens 0.02 -0.01 --curl 12 -10`, 2026-12-06): without the per-region
alignment (`--no-stored` shows the old behaviour for the template) regions were up to 34 % off the
stored template and the gate passed 190 of 500 tiles, as in the real run. With it, every region is
within 2.3 %, the gate passes 43–67 tiles, and the demo page counts 5 of 5 (open, missing hole,
spur) and 4 (short, all reachable), also upside down.
