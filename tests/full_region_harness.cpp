// Host harness for the full-board region path (main.cpp command_full_region):
//
//   full_region_harness <region.rgb565> <stored_template01.bin> <out_test01.bin> <out_temp01.bin>
//   full_region_harness <region.rgb565> - <out_test01.bin> <out_temp01.bin> <t_red> <t_green>
//
// The second form is a custom board: no stored template, the page's levels.
// region.rgb565: (2 * kWarpSize) x kWarpSize pixels, high byte first: the
// TEMPLATE region on the left, the TEST region on the right, as the phone page
// sends them. stored_template01.bin: the 640x640 0/1 stored template region.
// Runs the same steps as the firmware: level fit on the template half, both
// halves binarized and shifted, local refinement, then the gate on all 25
// tiles. Prints one key=value line; gate=<25 scores>.
//
//   g++ -O2 -std=c++17 -Ifirmware/pcb_bench/main tests/full_region_harness.cpp
//       firmware/pcb_bench/main/live.cpp firmware/pcb_bench/main/gate.cpp -o /tmp/full_region_harness

#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include "board.hpp"
#include "gate.hpp"
#include "live.hpp"

using namespace pcb::live;

static std::vector<uint8_t> read_file(const char *path, size_t n)
{
    std::vector<uint8_t> buf(n);
    FILE *f = fopen(path, "rb");
    if (!f || fread(buf.data(), 1, n, f) != n) {
        fprintf(stderr, "cannot read %zu bytes from %s\n", n, path);
        exit(2);
    }
    fclose(f);
    return buf;
}

static void write_file(const char *path, const std::vector<uint8_t> &b)
{
    FILE *f = fopen(path, "wb");
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 7) {
        fprintf(stderr, "usage: %s region.rgb565 stored01.bin out_test01.bin out_temp01.bin\n", argv[0]);
        return 2;
    }
    constexpr int W = kWarpSize;
    constexpr size_t N = static_cast<size_t>(kBoardPx) * kBoardPx;
    const auto rgb = read_file(argv[1], static_cast<size_t>(2 * W) * W * 2);
    const bool custom = argc == 7;
    const auto stored = custom ? std::vector<uint8_t>(N, 0) : read_file(argv[2], N);
    std::vector<uint8_t> temp(N), test(N), scratch(N), wr(W * W), wg(W * W);
    const AlignResult at = align_rectified_color(
        rgb.data(), 2 * W, W, 0, 0, custom ? nullptr : stored.data(), custom ? atoi(argv[5]) : -1,
        custom ? atoi(argv[6]) : -1, temp.data(), wr.data(), wg.data());
    if (!at.ok) {
        printf("ok=0 msg=%s\n", at.message);
        return 1;
    }
    const LocalRefine lrt = custom ? LocalRefine{} : refine_local(temp.data(), stored.data(), scratch.data());
    int tdiff = 0;
    for (size_t i = 0; i < N; ++i) {
        tdiff += temp[i] != stored[i];
    }
    const AlignResult ac = align_rectified_color(rgb.data(), 2 * W, W, W, 0, temp.data(), at.t_red,
                                                 at.t_green, test.data(), wr.data(), wg.data());
    const LocalRefine lr = refine_local(test.data(), temp.data(), scratch.data());
    // photo noise filter, as main.cpp kSnapRadius (SNAP_RADIUS=0 turns it off)
    const char *sr = getenv("SNAP_RADIUS");
    const int snap_radius = sr ? atoi(sr) : 2;
    if (snap_radius > 0) {
        std::vector<uint8_t> sa(N), sb(N);
        snap_to_template(test.data(), temp.data(), snap_radius, sa.data(), sb.data());
    }
    std::vector<uint8_t> gscratch(pcb::gate_scratch_bytes());
    printf("ok=1 t_red=%d t_green=%d tshift=%d,%d tdiff_pct=%.3f trefine=%d shift=%d,%d "
           "before_pct=%.3f after_pct=%.3f gate=",
           at.t_red, at.t_green, at.shift_x, at.shift_y, 100.0 * tdiff / N, lrt.max_shift,
           ac.shift_x, ac.shift_y, lr.before_pct, lr.after_pct);
    for (int t = 0; t < pcb::kTilesPerBoard; ++t) {
        const size_t off = pcb::tile_offset(t);
        printf("%s%d", t ? "," : "",
               pcb::gate_score(test.data() + off, temp.data() + off, pcb::kBoardSize,
                               pcb::kTileSize, pcb::kGateRadius, gscratch.data()));
    }
    printf("\n");
    write_file(argv[3], test);
    write_file(argv[4], temp);
    return 0;
}
