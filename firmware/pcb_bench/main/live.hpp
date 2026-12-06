// Live mode: turn one camera frame of a printed board sheet into a 640x640
// binary test image aligned to the stored template.
//
// The sheet (tools/make_prints.py) has the board image plus four solid black
// squares ("fiducials"), one diagonally outside each board corner. Steps:
//
//   1. optional flat-field correction (divide by a blank-paper frame);
//   2. Otsu threshold of the frame; dark connected blobs;
//   3. the four fiducials are the filled, square-ish blobs that are extreme in
//      the four diagonal directions; their geometry is checked;
//   4. the frame may be rotated by any multiple of 90 degrees or mirrored, so
//      all 8 ways of matching the four blobs to the four board corners are
//      tried on a coarse grid against the template, and the best one is kept;
//   5. a homography maps board pixels to camera pixels; the board is
//      resampled (bilinear) with a margin of kShiftRadius pixels;
//   6. Otsu on the resampled board gives the black/white threshold;
//   7. a +-kShiftRadius pixel shift search against the template removes the
//      last error left by the fiducial centres.
//
// Pixel value 1 is white (paper), 0 is black (ink), the same as DeepPCB.
//
// No ESP-IDF code here, so the whole file also builds and is tested on a PC.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace pcb {
namespace live {

constexpr int kBoardPx = 640;
// Fiducial geometry in board pixels; must match tools/make_prints.py.
constexpr float kFidSize = 56.0f;     // side of each black square
constexpr float kFidOffset = 60.0f;   // centre is this far outside the corner, in x and in y
constexpr int kShiftRadius = 6;       // shift search range, board pixels
constexpr int kWarpSize = kBoardPx + 2 * kShiftRadius;

struct Frame {
    const uint8_t *gray;   // row-major, w*h bytes
    int w;
    int h;
};

struct Point {
    float x;
    float y;
};

struct AlignResult {
    bool ok = false;
    char message[224] = {};

    int n_blobs = 0;            // dark blobs in the frame
    int n_candidates = 0;       // blobs that look like a filled square
    uint8_t frame_threshold = 0;
    uint8_t board_threshold = 0;

    Point fiducial[4] = {};     // camera position of the fiducial at board TL, TR, BR, BL
    float fiducial_area[4] = {};
    float board_side_px = 0;    // board side length in camera pixels (mean)
    double homography[9] = {};  // board pixel -> camera pixel

    int orientation = -1;       // 0..7: rotation (0..3) + 4 * mirrored
    int coarse_mismatch = 0;    // best orientation, of coarse_samples
    int coarse_second = 0;      // second-best orientation
    int coarse_samples = 0;
    int expected_board = -1;    // set by the caller, for messages only

    int shift_x = 0;            // applied shift, board pixels
    int shift_y = 0;
    int shift_mismatch = 0;     // of shift_samples, at the best shift
    int shift_samples = 0;
    bool light_retry = false;   // color path: retried without the light correction

    float sharpness = 0;        // mean |Laplacian| of the resampled board (relative)

    // Color path only (align_frame_color): the copper thresholds used.
    int t_red = -1;
    int t_green = -1;
    float paper_rgb[3] = {};    // mean light-corrected R, G, B outside the board (white balance check)
};

// Flat field: per-cell mean of a blank white sheet, applied as gray * 230 / bg.
struct FlatField {
    int w = 0;
    int h = 0;
    int cell = 16;
    int cw = 0;
    int ch = 0;
    uint16_t *mean = nullptr;   // cw*ch values, caller-owned storage
};

// Fill `ff->mean` from a blank-paper frame. `ff->mean` must hold
// ceil(w/cell)*ceil(h/cell) values.
void build_flat_field(const Frame &blank, FlatField *ff);
// In-place correction of a frame with the same size as the flat field.
void apply_flat_field(uint8_t *gray, int w, int h, const FlatField &ff);

// Without a recorded flat field: estimate the paper brightness from the frame
// itself (per-cell maximum, spread over +-`spread` cells so large black copper
// areas still see paper) and divide by it. Corrects vignetting and uneven
// light. `ff->mean` must hold ceil(w/cell)*ceil(h/cell) values.
void build_auto_background(const Frame &frame, int spread, FlatField *ff);

uint8_t otsu_threshold(const uint32_t hist[256]);

// A color camera frame (RGB565, 2 bytes per pixel, high byte first as the
// esp32-camera driver delivers it) plus a downscaled gray copy of it.
// The gray copy (`Frame`, w/scale x h/scale) is only used to find the corner
// squares and for light correction; the board itself is sampled from the
// full-resolution color pixels.
struct ColorFrame {
    const uint8_t *rgb565 = nullptr;
    int w = 0;
    int h = 0;
    int scale = 1;                     // full-res pixels per gray pixel
    const FlatField *light = nullptr;  // on the gray copy; null = no correction
};

// Downscale an RGB565 frame to gray (box average of scale x scale pixels,
// gray = (77 R + 150 G + 29 B) / 256). `gray` holds (w/scale)*(h/scale) bytes.
void rgb565_to_gray(const uint8_t *rgb565, int w, int h, int scale, uint8_t *gray);

// Color pipeline for PKU-trained models: the same corner squares and
// orientation/shift search as align_frame, but the board is binarized with
// the PKU copper rule (pcb_binarize.hpp, data/binarize.py):
//
//     copper = (red > t_red) | ((green > t_green) & (red <= t_red))
//     board pixel = 1 where there is NO copper
//
// t_red / t_green < 0 (a TEMPLATE capture): the levels are fitted so that the
// rule reproduces `template_board` (the PC binarization of the same template
// photo) as closely as possible -- the print and the camera change the
// colors, but not what is copper. Otherwise the given levels are used: pass
// the template capture's levels for the TEST capture, the protocol the
// training data used (data/pku.py thresholds each test photo at its
// template's levels). `template_board` is also the reference for the
// orientation and shift search (the camera-captured template for a TEST
// capture). `warp_r` and `warp_g` each hold kWarpSize^2 bytes.
AlignResult align_frame_color(const Frame &gray_small, const ColorFrame &color,
                              const uint8_t *template_board, int t_red, int t_green,
                              uint8_t *out_test, uint8_t *warp_r, uint8_t *warp_g);

// Full-board mode (phone page has already rectified the photo): the region is
// the kWarpSize x kWarpSize block at (x_off, y_off) of an RGB565 image of
// width w (high byte first), in board pixels -- the 640 board with a
// kShiftRadius margin on every side. Levels are fitted to `template_board`
// when t_red / t_green < 0 (a TEMPLATE region), otherwise used as given.
// Writes the shifted 640x640 0/1 board to `out_test`. `template_board` may be
// null when the levels are given (a custom board's template): no shift search.
AlignResult align_rectified_color(const uint8_t *rgb565, int w, int h, int x_off, int y_off,
                                  const uint8_t *template_board, int t_red, int t_green,
                                  uint8_t *out_test, uint8_t *warp_r, uint8_t *warp_g);

// Full pipeline. `template_board` is the stored 640x640 0/1 template.
// `out_test` receives the 640x640 0/1 aligned test image.
// `warp_scratch` must hold kWarpSize*kWarpSize bytes (resampled gray).
AlignResult align_frame(const Frame &frame, const uint8_t *template_board,
                        uint8_t *out_test, uint8_t *warp_scratch);

// Local refinement after the corner-square alignment. The four corner squares
// fix the board only at its corners, so a slightly mis-measured square (at the
// frame edge, in shadow, lens distortion) leaves a smooth residual error that
// grows across the board. This searches the best +-radius px shift of the test
// image against the template in each of the 5x5 tiles, median-filters the
// shift field (one tile with a defect or no copper cannot pull it away),
// interpolates it per pixel and resamples `test` in place.
// `scratch` holds kBoardPx^2 bytes.
struct LocalRefine {
    int dx[25] = {};
    int dy[25] = {};
    float before_pct = 0;   // pixels differing from the template, before / after
    float after_pct = 0;
    int max_shift = 0;      // largest |shift| in the filtered field
};
LocalRefine refine_local(uint8_t *test, const uint8_t *temp, uint8_t *scratch, int radius = 6);

// Photo noise filter for the binarized test board (full-board build). Two
// photos of the same print never binarize exactly alike: blur, exposure and a
// sub-pixel misfit move every copper edge by 1-3 px, so the XOR with the
// template is a thin outline along every edge. On the 2026-12-06 board 06
// photos that outline made the gate pass ~280 of 500 tiles and every model
// fire on most of them. Real defects are solid blobs (on PKU boards 06 and 11
// every defect keeps > 20 px after a 5x5 erosion of the XOR). So: open the XOR
// (erode, then dilate, square of side 2*radius+1) and keep only what survives:
// test = template XOR opened(test XOR template). `a` and `b` are scratch of
// kBoardPx^2 bytes each. Returns the number of test pixels changed.
int snap_to_template(uint8_t *test, const uint8_t *temp, int radius, uint8_t *a, uint8_t *b);

// Optional: called between long steps and every few rows, so the firmware can
// let other tasks run (the task watchdog). Not needed on a PC.
void set_yield(void (*fn)());

// Board-pixel -> camera-pixel mapping with a homography.
Point apply_homography(const double h[9], float x, float y);

// 4-point homography: maps src[i] to dst[i]. Returns false if singular.
bool solve_homography(const Point src[4], const Point dst[4], double h[9]);

}  // namespace live
}  // namespace pcb
