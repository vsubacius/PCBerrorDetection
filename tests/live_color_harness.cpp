// Host harness for the color live path (firmware/pcb_bench/main/live.cpp).
//
//   live_color_harness <frame.rgb565> <w> <h> <template01.bin> <t_red> <t_green> <out01.bin>
//
// frame.rgb565: w*h*2 bytes, high byte first (as esp32-camera delivers it).
// template01.bin: 640*640 bytes of 0/1, the orientation/shift reference.
// Runs the same steps as the firmware's t / c commands: gray copy, automatic
// light correction, align_frame_color. Writes the aligned 0/1 board and prints
// one line of key=value results.

#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <vector>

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

int main(int argc, char **argv)
{
    // live_color_harness --refine test01.bin temp01.bin out01.bin
    if (argc == 5 && std::string(argv[1]) == "--refine") {
        std::vector<uint8_t> test = read_file(argv[2], static_cast<size_t>(kBoardPx) * kBoardPx);
        const std::vector<uint8_t> tmp = read_file(argv[3], static_cast<size_t>(kBoardPx) * kBoardPx);
        std::vector<uint8_t> scratch(test.size());
        const LocalRefine r = refine_local(test.data(), tmp.data(), scratch.data());
        printf("before=%.3f after=%.3f max_shift=%d dx=", r.before_pct, r.after_pct, r.max_shift);
        for (int t = 0; t < 25; ++t) printf("%d%s", r.dx[t], t < 24 ? "," : " dy=");
        for (int t = 0; t < 25; ++t) printf("%d%s", r.dy[t], t < 24 ? "," : "\n");
        FILE *o = fopen(argv[4], "wb");
        fwrite(test.data(), 1, test.size(), o);
        fclose(o);
        return 0;
    }
    if (argc != 8) {
        fprintf(stderr, "usage: %s frame.rgb565 w h template01.bin t_red t_green out01.bin\n", argv[0]);
        return 2;
    }
    const int w = atoi(argv[2]);
    const int h = atoi(argv[3]);
    const std::vector<uint8_t> rgb = read_file(argv[1], static_cast<size_t>(w) * h * 2);
    const std::vector<uint8_t> temp = read_file(argv[4], static_cast<size_t>(kBoardPx) * kBoardPx);
    const int t_red = atoi(argv[5]);
    const int t_green = atoi(argv[6]);

    const int scale = (w + 799) / 800;
    const int gw = w / scale;
    const int gh = h / scale;
    std::vector<uint8_t> gray(static_cast<size_t>(gw) * gh);
    rgb565_to_gray(rgb.data(), w, h, scale, gray.data());

    std::vector<uint16_t> cells((gw / 32 + 1) * (gh / 32 + 1));
    FlatField ff;
    ff.cell = 32;
    ff.mean = cells.data();
    const Frame f = {gray.data(), gw, gh};
    build_auto_background(f, 3, &ff);
    apply_flat_field(gray.data(), gw, gh, ff);

    ColorFrame cf;
    cf.rgb565 = rgb.data();
    cf.w = w;
    cf.h = h;
    cf.scale = scale;
    cf.light = &ff;
    std::vector<uint8_t> out(static_cast<size_t>(kBoardPx) * kBoardPx);
    std::vector<uint8_t> wr(static_cast<size_t>(kWarpSize) * kWarpSize);
    std::vector<uint8_t> wg(wr.size());
    const AlignResult a = align_frame_color(f, cf, temp.data(), t_red, t_green, out.data(),
                                            wr.data(), wg.data());
    LocalRefine lr;
    if (a.ok && !getenv("NO_REFINE")) {
        std::vector<uint8_t> scratch(out.size());
        lr = refine_local(out.data(), temp.data(), scratch.data());
    }
    printf("ok=%d orientation=%d t_red=%d t_green=%d shift=%d,%d mismatch_pct=%.3f "
           "board_px=%.1f paper=%.0f/%.0f/%.0f refine=%.2f->%.2f msg=%s\n",
           a.ok, a.orientation, a.t_red, a.t_green, a.shift_x, a.shift_y,
           a.shift_samples ? 100.0 * a.shift_mismatch / a.shift_samples : -1.0, a.board_side_px,
           a.paper_rgb[0], a.paper_rgb[1], a.paper_rgb[2], lr.before_pct, lr.after_pct, a.message);
    FILE *o = fopen(argv[7], "wb");
    fwrite(out.data(), 1, out.size(), o);
    fclose(o);
    return a.ok ? 0 : 1;
}
