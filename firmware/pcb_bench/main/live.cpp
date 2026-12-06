#include "live.hpp"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <stdlib.h>

#include <algorithm>
#include <vector>

namespace pcb {
namespace live {

namespace {

void (*g_yield)() = nullptr;

inline void yield_now()
{
    if (g_yield != nullptr) {
        g_yield();
    }
}

// The ESP32-S3 FPU is single precision only; double math runs in software and
// is very slow. Hot loops use this float copy of the homography.
struct HomographyF {
    float h[9];
    explicit HomographyF(const double d[9])
    {
        for (int i = 0; i < 9; ++i) {
            h[i] = static_cast<float>(d[i]);
        }
    }
    Point map(float x, float y) const
    {
        const float inv = 1.0f / (h[6] * x + h[7] * y + h[8]);
        return {(h[0] * x + h[1] * y + h[2]) * inv, (h[3] * x + h[4] * y + h[5]) * inv};
    }
};

// --------------------------------------------------------------- blobs ----

struct Blob {
    int area = 0;
    double sum_x = 0;
    double sum_y = 0;
    int min_x = 1 << 30;
    int min_y = 1 << 30;
    int max_x = -1;
    int max_y = -1;
    bool touches_border = false;
};

struct Run {
    int y;
    int x0;
    int x1;   // inclusive
    int parent;
};

int find_root(std::vector<Run> &runs, int i)
{
    while (runs[i].parent != i) {
        runs[i].parent = runs[runs[i].parent].parent;
        i = runs[i].parent;
    }
    return i;
}

void unite(std::vector<Run> &runs, int a, int b)
{
    a = find_root(runs, a);
    b = find_root(runs, b);
    if (a != b) {
        if (a < b) {
            runs[b].parent = a;
        } else {
            runs[a].parent = b;
        }
    }
}

// 8-connected dark (gray <= threshold) blobs, by run-length union-find.
std::vector<Blob> dark_blobs(const Frame &f, uint8_t threshold)
{
    std::vector<Run> runs;
    runs.reserve(static_cast<size_t>(f.h) * 8);
    int prev_begin = 0;
    int prev_end = 0;
    for (int y = 0; y < f.h; ++y) {
        const uint8_t *row = f.gray + static_cast<size_t>(y) * f.w;
        const int begin = static_cast<int>(runs.size());
        int x = 0;
        while (x < f.w) {
            while (x < f.w && row[x] > threshold) {
                ++x;
            }
            if (x >= f.w) {
                break;
            }
            const int x0 = x;
            while (x < f.w && row[x] <= threshold) {
                ++x;
            }
            const int id = static_cast<int>(runs.size());
            runs.push_back({y, x0, x - 1, id});
            // 8-connectivity: overlap with the previous row's runs, widened by 1.
            for (int p = prev_begin; p < prev_end; ++p) {
                if (runs[p].x1 >= x0 - 1 && runs[p].x0 <= x) {
                    unite(runs, id, p);
                }
            }
        }
        prev_begin = begin;
        prev_end = static_cast<int>(runs.size());
    }

    std::vector<int> blob_of(runs.size(), -1);
    std::vector<Blob> blobs;
    for (size_t i = 0; i < runs.size(); ++i) {
        const int root = find_root(runs, static_cast<int>(i));
        if (blob_of[root] < 0) {
            blob_of[root] = static_cast<int>(blobs.size());
            blobs.emplace_back();
        }
        Blob &b = blobs[blob_of[root]];
        const Run &r = runs[i];
        const int n = r.x1 - r.x0 + 1;
        b.area += n;
        b.sum_x += (static_cast<double>(r.x0) + r.x1) * 0.5 * n;
        b.sum_y += static_cast<double>(r.y) * n;
        b.min_x = std::min(b.min_x, r.x0);
        b.max_x = std::max(b.max_x, r.x1);
        b.min_y = std::min(b.min_y, r.y);
        b.max_y = std::max(b.max_y, r.y);
        // Within 3 px of the frame edge counts as touching it: a corner square
        // cut by the edge has a shifted centre and would skew the whole fit.
        if (r.x0 <= 2 || r.x1 >= f.w - 3 || r.y <= 2 || r.y >= f.h - 3) {
            b.touches_border = true;
        }
    }
    return blobs;
}

// ---------------------------------------------------------- sampling ----

inline float bilinear(const Frame &f, float x, float y)
{
    if (x < 0 || y < 0 || x > f.w - 1.001f || y > f.h - 1.001f) {
        return 255.0f;   // outside the frame: treat as paper
    }
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float ax = x - x0;
    const float ay = y - y0;
    const uint8_t *p = f.gray + static_cast<size_t>(y0) * f.w + x0;
    const float top = p[0] + ax * (p[1] - p[0]);
    const float bottom = p[f.w] + ax * (p[f.w + 1] - p[f.w]);
    return top + ay * (bottom - top);
}

// Board-pixel position of the fiducial at board corner c (TL, TR, BR, BL).
Point fiducial_board_position(int c)
{
    const float lo = -kFidOffset;
    const float hi = kBoardPx + kFidOffset;
    switch (c) {
    case 0: return {lo, lo};
    case 1: return {hi, lo};
    case 2: return {hi, hi};
    default: return {lo, hi};
    }
}

float distance(const Point &a, const Point &b)
{
    return hypotf(a.x - b.x, a.y - b.y);
}

bool find_fiducials(const Frame &frame, AlignResult &r, Point img_pt[4], float img_area[4],
                    float *mean_side_out)
{
    // 1. Frame threshold.
    uint32_t hist[256] = {};
    for (size_t i = 0, n = static_cast<size_t>(frame.w) * frame.h; i < n; ++i) {
        hist[frame.gray[i]]++;
    }
    r.frame_threshold = otsu_threshold(hist);

    // 2. Dark blobs, and the ones that look like a filled square.
    yield_now();
    const std::vector<Blob> blobs = dark_blobs(frame, r.frame_threshold);
    yield_now();
    r.n_blobs = static_cast<int>(blobs.size());
    const float frame_area = static_cast<float>(frame.w) * frame.h;
    std::vector<int> cand;
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob &b = blobs[i];
        if (b.touches_border) {
            continue;
        }
        const float bw = static_cast<float>(b.max_x - b.min_x + 1);
        const float bh = static_cast<float>(b.max_y - b.min_y + 1);
        const float fill = b.area / (bw * bh);
        const float aspect = bw / bh;
        if (b.area < 0.00015f * frame_area || b.area > 0.03f * frame_area) {
            continue;
        }
        if (fill < 0.5f || aspect < 0.5f || aspect > 2.0f) {
            continue;
        }
        cand.push_back(static_cast<int>(i));
    }
    r.n_candidates = static_cast<int>(cand.size());
    if (cand.size() < 4) {
        snprintf(r.message, sizeof(r.message),
                 "only %d square-ish dark blobs found (need the 4 corner squares); "
                 "check that all 4 squares are in view with a margin from the frame edge",
                 r.n_candidates);
        return false;
    }

    // 3. Try every set of 4 among the largest candidates (a phone photo can also
    //    show the other sheet on the page and the printed labels). Each set is
    //    ordered image TL, TR, BR, BL by its extremes in the diagonal
    //    directions and must pass the shape check: a near-square quadrilateral
    //    of similar blobs, blob size matching the corner squares. Of the sets
    //    that pass, the one whose centre is nearest the frame centre wins.
    std::sort(cand.begin(), cand.end(),
              [&](int a, int b) { return blobs[a].area > blobs[b].area; });
    if (cand.size() > 14) {
        cand.resize(14);
    }
    const int nc = static_cast<int>(cand.size());
    const int dir_x[4] = {-1, 1, 1, -1};
    const int dir_y[4] = {-1, -1, 1, 1};
    const float expected_ratio = kFidSize / (kBoardPx + 2 * kFidOffset);
    float best_score = 1e30f;
    char first_fail[160] = "";
    int n_sets = 0;
    for (int i0 = 0; i0 < nc; ++i0)
    for (int i1 = i0 + 1; i1 < nc; ++i1)
    for (int i2 = i1 + 1; i2 < nc; ++i2)
    for (int i3 = i2 + 1; i3 < nc; ++i3) {
        const int set[4] = {cand[i0], cand[i1], cand[i2], cand[i3]};
        int pick[4];
        bool distinct = true;
        for (int d = 0; d < 4 && distinct; ++d) {
            double best = -1e30;
            pick[d] = -1;
            for (int i : set) {
                const Blob &b = blobs[i];
                const double s = dir_x[d] * b.sum_x / b.area + dir_y[d] * b.sum_y / b.area;
                if (s > best) {
                    best = s;
                    pick[d] = i;
                }
            }
            for (int e = 0; e < d; ++e) {
                distinct = distinct && pick[d] != pick[e];
            }
        }
        if (!distinct) {
            continue;
        }
        ++n_sets;
        Point pt[4];
        float area[4];
        for (int d = 0; d < 4; ++d) {
            const Blob &b = blobs[pick[d]];
            pt[d] = {static_cast<float>(b.sum_x / b.area), static_cast<float>(b.sum_y / b.area)};
            area[d] = static_cast<float>(b.area);
        }
        float side[4];
        for (int d = 0; d < 4; ++d) {
            side[d] = distance(pt[d], pt[(d + 1) % 4]);
        }
        const float side_min = *std::min_element(side, side + 4);
        const float side_max = *std::max_element(side, side + 4);
        const float diag_ratio = distance(pt[0], pt[2]) / std::max(1.0f, distance(pt[1], pt[3]));
        const float area_min = *std::min_element(area, area + 4);
        const float area_max = *std::max_element(area, area + 4);
        const float mean_side = (side[0] + side[1] + side[2] + side[3]) / 4;
        const float size_ratio = sqrtf((area_min + area_max) / 2) / mean_side;
        if (side_max > 1.5f * side_min || diag_ratio > 1.3f || diag_ratio < 1 / 1.3f ||
            area_max > 2.5f * area_min || size_ratio < 0.5f * expected_ratio ||
            size_ratio > 2.0f * expected_ratio) {
            if (first_fail[0] == 0) {   // the set of the 4 largest blobs, usually
                snprintf(first_fail, sizeof(first_fail),
                         "sides %.0f..%.0f px, diagonal ratio %.2f, blob areas %.0f..%.0f, "
                         "size ratio %.3f vs %.3f",
                         side_min, side_max, diag_ratio, area_min, area_max, size_ratio,
                         expected_ratio);
            }
            continue;
        }
        // A corner-square-sized blob inside the quad means the set spans two
        // sheets (e.g. the top squares of both sheets on the page).
        int inside = 0;
        for (int i : cand) {
            const Blob &b = blobs[i];
            if (i == pick[0] || i == pick[1] || i == pick[2] || i == pick[3] ||
                b.area < 0.5f * area_min || b.area > 2.0f * area_max) {
                continue;
            }
            const Point p = {static_cast<float>(b.sum_x / b.area), static_cast<float>(b.sum_y / b.area)};
            bool in = true;
            for (int d = 0; d < 4 && in; ++d) {
                const Point &a = pt[d];
                const Point &c = pt[(d + 1) % 4];
                in = (c.x - a.x) * (p.y - a.y) - (c.y - a.y) * (p.x - a.x) > 0;   // TL,TR,BR,BL: clockwise
            }
            inside += in;
        }
        const float cx = (pt[0].x + pt[1].x + pt[2].x + pt[3].x) / 4 - frame.w / 2.0f;
        const float cy = (pt[0].y + pt[1].y + pt[2].y + pt[3].y) / 4 - frame.h / 2.0f;
        const float score = hypotf(cx, cy) / mean_side + 0.5f * (side_max / side_min - 1) +
                            0.2f * (area_max / area_min - 1) + 5.0f * inside;
        if (score < best_score) {
            best_score = score;
            for (int d = 0; d < 4; ++d) {
                img_pt[d] = pt[d];
                img_area[d] = area[d];
            }
            *mean_side_out = mean_side;
        }
    }
    if (best_score >= 1e29f) {
        if (n_sets == 0) {
            snprintf(r.message, sizeof(r.message),
                     "corner squares not found: no 4 blobs form a quadrilateral "
                     "(sheet rotated more than ~30 degrees?)");
        } else {
            snprintf(r.message, sizeof(r.message),
                     "corner squares failed the shape check for all %d sets of 4 blobs "
                     "(largest 4: %s)", n_sets, first_fail);
        }
        return false;
    }
    return true;
}

// Steps 4: try the 8 ways to match the four blobs to the board corners.
// bit_at(x, y) is the 0/1 board value at a camera position.
template <typename BitAt>
bool choose_orientation(const Point img_pt[4], const float img_area[4], float mean_side,
                        const uint8_t *template_board, BitAt bit_at, AlignResult &r,
                        int max_mismatch_pct = 15)
{
    // 4. Try the 8 ways to match image corners to board corners.
    //    Image picks are in clockwise order (TL, TR, BR, BL in image coords).
    //    Board corners are also clockwise in board coords (y down). A mirror
    //    reverses the order.
    constexpr int kCoarse = 64;   // coarse grid per side
    r.coarse_samples = kCoarse * kCoarse;
    int best_mis = 1 << 30;
    int second_mis = 1 << 30;
    double best_h[9] = {};
    int best_o = -1;
    for (int o = 0; o < 8; ++o) {
        const int rot = o & 3;
        const bool mirror = o >= 4;
        Point src[4];
        for (int d = 0; d < 4; ++d) {
            const int corner = mirror ? ((rot - d) % 4 + 4) % 4 : (rot + d) % 4;
            src[d] = fiducial_board_position(corner);
        }
        double h[9];
        if (!solve_homography(src, img_pt, h)) {
            continue;
        }
        const HomographyF hf(h);
        int mis = 0;
        for (int gy = 0; gy < kCoarse; ++gy) {
            const int by = gy * kBoardPx / kCoarse + kBoardPx / (2 * kCoarse);
            for (int gx = 0; gx < kCoarse; ++gx) {
                const int bx = gx * kBoardPx / kCoarse + kBoardPx / (2 * kCoarse);
                const Point p = hf.map(static_cast<float>(bx), static_cast<float>(by));
                const uint8_t bit = bit_at(p.x, p.y);
                mis += bit != template_board[by * kBoardPx + bx];
            }
        }
        if (mis < best_mis) {
            second_mis = best_mis;
            best_mis = mis;
            best_o = o;
            memcpy(best_h, h, sizeof(h));
        } else if (mis < second_mis) {
            second_mis = mis;
        }
    }
    if (best_o < 0) {
        snprintf(r.message, sizeof(r.message), "homography failed for every orientation");
        return false;
    }
    // A real match disagrees with the template on a few percent of samples
    // (defects, print and camera error); a wrong one on a third or more.
    if (best_mis > r.coarse_samples * max_mismatch_pct / 100) {
        snprintf(r.message, sizeof(r.message),
                 "the printed board does not match the stored template (best %d of %d samples "
                 "differ, need < %d%%): wrong board number selected, or a corner square not in view",
                 best_mis, r.coarse_samples, max_mismatch_pct);
        r.orientation = best_o;
        r.coarse_mismatch = best_mis;
        r.coarse_second = second_mis;
        return false;
    }
    r.orientation = best_o;
    r.coarse_mismatch = best_mis;
    r.coarse_second = second_mis;
    memcpy(r.homography, best_h, sizeof(best_h));
    for (int c = 0; c < 4; ++c) {
        const Point fp = fiducial_board_position(c);
        const Point ip = apply_homography(best_h, fp.x, fp.y);
        // The image blob nearest to where board corner c's fiducial maps.
        int nearest = 0;
        for (int d = 1; d < 4; ++d) {
            if (distance(img_pt[d], ip) < distance(img_pt[nearest], ip)) {
                nearest = d;
            }
        }
        r.fiducial[c] = img_pt[nearest];
        r.fiducial_area[c] = img_area[nearest];
    }
    r.board_side_px = mean_side * kBoardPx / (kBoardPx + 2 * kFidOffset);

    return true;
}

// Step 7: shift search of a 0/1 resampled board (kWarpSize^2, margin
// kShiftRadius) against the template; writes the aligned 640x640 board.
void shift_search(const uint8_t *warp01, const uint8_t *template_board, AlignResult &r,
                  uint8_t *out_test)
{
    auto mismatch = [&](int dx, int dy, int step) {
        int mis = 0;
        for (int y = 0; y < kBoardPx; y += step) {
            const uint8_t *w = warp01 + static_cast<size_t>(y + kShiftRadius + dy) * kWarpSize
                               + kShiftRadius + dx;
            const uint8_t *t = template_board + static_cast<size_t>(y) * kBoardPx;
            for (int x = 0; x < kBoardPx; x += step) {
                mis += w[x] ^ t[x];
            }
        }
        return mis;
    };
    // Coarse pass: keep the 4 best shifts.
    constexpr int kKeep = 4;
    int keep_mis[kKeep];
    int keep_dx[kKeep];
    int keep_dy[kKeep];
    for (int k = 0; k < kKeep; ++k) {
        keep_mis[k] = 1 << 30;
        keep_dx[k] = 0;
        keep_dy[k] = 0;
    }
    for (int dy = -kShiftRadius; dy <= kShiftRadius; ++dy) {
        for (int dx = -kShiftRadius; dx <= kShiftRadius; ++dx) {
            const int mis = mismatch(dx, dy, 4);
            int worst = 0;
            for (int k = 1; k < kKeep; ++k) {
                if (keep_mis[k] > keep_mis[worst]) {
                    worst = k;
                }
            }
            if (mis < keep_mis[worst]) {
                keep_mis[worst] = mis;
                keep_dx[worst] = dx;
                keep_dy[worst] = dy;
            }
        }
        yield_now();
    }
    // Fine pass: each kept shift and its 8 neighbours, on every 2nd pixel.
    int best_shift_mis = 1 << 30;
    r.shift_samples = (kBoardPx / 2) * (kBoardPx / 2);
    for (int k = 0; k < kKeep; ++k) {
        for (int ny = -1; ny <= 1; ++ny) {
            for (int nx = -1; nx <= 1; ++nx) {
                const int dx = keep_dx[k] + nx;
                const int dy = keep_dy[k] + ny;
                if (abs(dx) > kShiftRadius || abs(dy) > kShiftRadius) {
                    continue;
                }
                const int mis = mismatch(dx, dy, 2);
                // Prefer the smaller shift on ties.
                if (mis < best_shift_mis ||
                    (mis == best_shift_mis && abs(dx) + abs(dy) < abs(r.shift_x) + abs(r.shift_y))) {
                    best_shift_mis = mis;
                    r.shift_x = dx;
                    r.shift_y = dy;
                }
            }
        }
    }
    r.shift_mismatch = best_shift_mis;

    for (int y = 0; y < kBoardPx; ++y) {
        const uint8_t *w = warp01 + static_cast<size_t>(y + kShiftRadius + r.shift_y) * kWarpSize
                           + kShiftRadius + r.shift_x;
        memcpy(out_test + static_cast<size_t>(y) * kBoardPx, w, kBoardPx);
    }
}


// ------------------------------------------------------------- color ----

struct Rg {
    float r;
    float g;
};

inline void unpack565(const uint8_t *p, int *r, int *g, int *b)
{
    const int hb = p[0];
    const int lb = p[1];
    const int r5 = hb >> 3;
    const int g6 = ((hb & 0x07) << 3) | (lb >> 5);
    const int b5 = lb & 0x1F;
    *r = (r5 << 3) | (r5 >> 2);
    *g = (g6 << 2) | (g6 >> 4);
    *b = (b5 << 3) | (b5 >> 2);
}

// Light-correction gain (230 / paper brightness) at a full-resolution
// position, interpolated between the cells of a flat field on the gray copy.
struct LightGain {
    const FlatField *ff = nullptr;
    int scale = 1;
    std::vector<float> gain;
    LightGain(const FlatField *f, int s) : ff(f), scale(s)
    {
        if (ff != nullptr && ff->mean != nullptr) {
            gain.resize(static_cast<size_t>(ff->cw) * ff->ch);
            for (int i = 0; i < ff->cw * ff->ch; ++i) {
                gain[i] = 230.0f / std::max<int>(1, ff->mean[i]);
            }
        }
    }
    float at(float x, float y) const
    {
        if (gain.empty()) {
            return 1.0f;
        }
        float fx = (x / scale + 0.5f) / ff->cell - 0.5f;
        float fy = (y / scale + 0.5f) / ff->cell - 0.5f;
        fx = std::max(0.0f, std::min(fx, static_cast<float>(ff->cw - 1)));
        fy = std::max(0.0f, std::min(fy, static_cast<float>(ff->ch - 1)));
        const int x0 = std::min(static_cast<int>(fx), std::max(0, ff->cw - 2));
        const int y0 = std::min(static_cast<int>(fy), std::max(0, ff->ch - 2));
        const int x1 = std::min(x0 + 1, ff->cw - 1);
        const int y1 = std::min(y0 + 1, ff->ch - 1);
        const float ax = fx - x0;
        const float ay = fy - y0;
        const float top = gain[y0 * ff->cw + x0] + ax * (gain[y0 * ff->cw + x1] - gain[y0 * ff->cw + x0]);
        const float bot = gain[y1 * ff->cw + x0] + ax * (gain[y1 * ff->cw + x1] - gain[y1 * ff->cw + x0]);
        return top + ay * (bot - top);
    }
};

// Bilinear red and green at a full-resolution position, light-corrected.
inline Rg sample_rg(const ColorFrame &c, const LightGain &lg, float x, float y)
{
    if (x < 0 || y < 0 || x > c.w - 1.001f || y > c.h - 1.001f) {
        return {255.0f, 255.0f};   // outside the frame: paper
    }
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float ax = x - x0;
    const float ay = y - y0;
    const uint8_t *p = c.rgb565 + (static_cast<size_t>(y0) * c.w + x0) * 2;
    const size_t stride = static_cast<size_t>(c.w) * 2;
    int r[4], g[4], b;
    unpack565(p, &r[0], &g[0], &b);
    unpack565(p + 2, &r[1], &g[1], &b);
    unpack565(p + stride, &r[2], &g[2], &b);
    unpack565(p + stride + 2, &r[3], &g[3], &b);
    const float rt = r[0] + ax * (r[1] - r[0]);
    const float rb = r[2] + ax * (r[3] - r[2]);
    const float gt = g[0] + ax * (g[1] - g[0]);
    const float gb = g[2] + ax * (g[3] - g[2]);
    const float k = lg.at(x, y);
    return {std::min(255.0f, k * (rt + ay * (rb - rt))), std::min(255.0f, k * (gt + ay * (gb - gt)))};
}

inline uint8_t no_copper(int r, int g, int t_red, int t_green)
{
    const bool copper = r > t_red || (g > t_green && r <= t_red);
    return copper ? 0 : 1;
}


// Copper thresholds fitted to a reference: the (t_red, t_green) for which the
// copper rule reproduces `label` (0/1, 1 = no copper) on the given samples
// with the fewest disagreements. Used on the TEMPLATE sheet: the printed
// photo goes through a printer and a camera, so its colors are not the
// photo's, but the reference binarization of the same template is known.
// Levels are searched in steps of 4 (64 bins); a threshold t means "> t".
struct Fit {
    int t_red = -1;
    int t_green = -1;
    int mismatch = 1 << 30;
};

class ThresholdFit {
public:
    ThresholdFit() : h0_(64 * 64, 0), h1_(64 * 64, 0) {}
    void add(int red, int green, uint8_t label)
    {
        (label ? h1_ : h0_)[(red >> 2) * 64 + (green >> 2)]++;
    }
    Fit solve() const
    {
        uint32_t total1 = 0;
        for (uint32_t v : h1_) {
            total1 += v;
        }
        std::vector<uint32_t> g0(64, 0), g1(64, 0);   // green histograms of red-bin <= kr
        uint32_t below1 = 0;
        Fit best;
        for (int kr = 0; kr < 64; ++kr) {
            for (int g = 0; g < 64; ++g) {
                g0[g] += h0_[kr * 64 + g];
                g1[g] += h1_[kr * 64 + g];
                below1 += h1_[kr * 64 + g];
            }
            // red > t_red: predicted copper; wrong where label 1.
            const uint32_t above_wrong = total1 - below1;
            uint32_t cum0 = 0, cum1 = 0;
            for (int kg = 0; kg < 64; ++kg) {
                cum0 += g0[kg];   // green <= t_green: predicted no copper; wrong where label 0
                cum1 += g1[kg];
                const uint32_t mis = above_wrong + cum0 + (below1 - cum1);
                if (static_cast<int>(mis) < best.mismatch) {
                    best.mismatch = static_cast<int>(mis);
                    best.t_red = kr * 4 + 3;
                    best.t_green = kg * 4 + 3;
                }
            }
        }
        return best;
    }

private:
    std::vector<uint32_t> h0_;
    std::vector<uint32_t> h1_;
};

}  // namespace

// ------------------------------------------------------------ public ----

namespace {
int median9(int v[9])
{
    std::sort(v, v + 9);
    return v[4];
}

int board_mismatch(const uint8_t *a, const uint8_t *b)
{
    int n = 0;
    for (int i = 0; i < kBoardPx * kBoardPx; ++i) {
        n += a[i] != b[i];
    }
    return n;
}
}  // namespace

LocalRefine refine_local(uint8_t *test, const uint8_t *temp, uint8_t *scratch, int radius)
{
    LocalRefine r;
    constexpr int kTile = 160;
    constexpr int kStride = 120;
    constexpr int kGrid = 5;
    r.before_pct = 100.0f * board_mismatch(test, temp) / (kBoardPx * kBoardPx);

    // 1. Best shift per tile: corrected(x, y) = test(x + dx, y + dy). Every
    //    second pixel in each direction; the border band of `radius` is skipped
    //    so every sample stays on the board.
    int raw_dx[kGrid * kGrid];
    int raw_dy[kGrid * kGrid];
    for (int t = 0; t < kGrid * kGrid; ++t) {
        const int x0 = std::max(radius, (t % kGrid) * kStride);
        const int y0 = std::max(radius, (t / kGrid) * kStride);
        const int x1 = std::min(kBoardPx - radius, (t % kGrid) * kStride + kTile);
        const int y1 = std::min(kBoardPx - radius, (t / kGrid) * kStride + kTile);
        int best = 1 << 30;
        int best_dx = 0;
        int best_dy = 0;
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                int cost = 0;
                for (int y = y0; y < y1 && cost < best; y += 2) {
                    const uint8_t *tr = temp + static_cast<size_t>(y) * kBoardPx;
                    const uint8_t *sr = test + static_cast<size_t>(y + dy) * kBoardPx + dx;
                    for (int x = x0; x < x1; x += 2) {
                        cost += tr[x] != sr[x];
                    }
                }
                // Ties go to the smaller shift.
                const int mag = dx * dx + dy * dy;
                if (cost < best || (cost == best && mag < best_dx * best_dx + best_dy * best_dy)) {
                    best = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
        raw_dx[t] = best_dx;
        raw_dy[t] = best_dy;
        yield_now();
    }

    // 2. 3x3 median of the shift field (edges use the available neighbours,
    //    padded with the tile's own value).
    for (int t = 0; t < kGrid * kGrid; ++t) {
        const int tx = t % kGrid;
        const int ty = t / kGrid;
        int vx[9];
        int vy[9];
        int k = 0;
        for (int oy = -1; oy <= 1; ++oy) {
            for (int ox = -1; ox <= 1; ++ox) {
                const int nx = tx + ox;
                const int ny = ty + oy;
                const bool in = nx >= 0 && nx < kGrid && ny >= 0 && ny < kGrid;
                vx[k] = in ? raw_dx[ny * kGrid + nx] : raw_dx[t];
                vy[k] = in ? raw_dy[ny * kGrid + nx] : raw_dy[t];
                ++k;
            }
        }
        r.dx[t] = median9(vx);
        r.dy[t] = median9(vy);
        r.max_shift = std::max(r.max_shift, std::max(std::abs(r.dx[t]), std::abs(r.dy[t])));
    }

    // 3. Per-pixel shift, bilinear between tile centres (80 + 120 i), rounded;
    //    nearest-neighbour resample of the 0/1 board.
    for (int y = 0; y < kBoardPx; ++y) {
        float gy = (y - 80.0f) / kStride;
        gy = std::min(std::max(gy, 0.0f), kGrid - 1.001f);
        const int iy = static_cast<int>(gy);
        const float ay = gy - iy;
        uint8_t *out = scratch + static_cast<size_t>(y) * kBoardPx;
        for (int x = 0; x < kBoardPx; ++x) {
            float gx = (x - 80.0f) / kStride;
            gx = std::min(std::max(gx, 0.0f), kGrid - 1.001f);
            const int ix = static_cast<int>(gx);
            const float ax = gx - ix;
            const int a = iy * kGrid + ix;
            const int b = a + 1;
            const int c = a + kGrid;
            const int d = c + 1;
            const float fx = (1 - ay) * ((1 - ax) * r.dx[a] + ax * r.dx[b]) +
                             ay * ((1 - ax) * r.dx[c] + ax * r.dx[d]);
            const float fy = (1 - ay) * ((1 - ax) * r.dy[a] + ax * r.dy[b]) +
                             ay * ((1 - ax) * r.dy[c] + ax * r.dy[d]);
            int sx = x + static_cast<int>(lroundf(fx));
            int sy = y + static_cast<int>(lroundf(fy));
            sx = std::min(std::max(sx, 0), kBoardPx - 1);
            sy = std::min(std::max(sy, 0), kBoardPx - 1);
            out[x] = test[static_cast<size_t>(sy) * kBoardPx + sx];
        }
        if ((y & 63) == 0) {
            yield_now();
        }
    }
    const int after = board_mismatch(scratch, temp);
    r.after_pct = 100.0f * after / (kBoardPx * kBoardPx);
    // Keep the refinement only if it helped.
    if (r.after_pct < r.before_pct) {
        memcpy(test, scratch, static_cast<size_t>(kBoardPx) * kBoardPx);
    } else {
        r.after_pct = r.before_pct;
        for (int t = 0; t < kGrid * kGrid; ++t) {
            r.dx[t] = r.dy[t] = 0;
        }
        r.max_shift = 0;
    }
    return r;
}

void set_yield(void (*fn)())
{
    g_yield = fn;
}

uint8_t otsu_threshold(const uint32_t hist[256])
{
    double total = 0;
    double sum = 0;
    for (int i = 0; i < 256; ++i) {
        total += hist[i];
        sum += static_cast<double>(i) * hist[i];
    }
    double w0 = 0;
    double sum0 = 0;
    double best = -1;
    int best_t = 127;
    for (int t = 0; t < 256; ++t) {
        w0 += hist[t];
        if (w0 == 0) {
            continue;
        }
        const double w1 = total - w0;
        if (w1 == 0) {
            break;
        }
        sum0 += static_cast<double>(t) * hist[t];
        const double m0 = sum0 / w0;
        const double m1 = (sum - sum0) / w1;
        const double between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if (between > best) {
            best = between;
            best_t = t;
        }
    }
    return static_cast<uint8_t>(best_t);
}

void build_flat_field(const Frame &blank, FlatField *ff)
{
    ff->w = blank.w;
    ff->h = blank.h;
    ff->cw = (blank.w + ff->cell - 1) / ff->cell;
    ff->ch = (blank.h + ff->cell - 1) / ff->cell;
    for (int cy = 0; cy < ff->ch; ++cy) {
        for (int cx = 0; cx < ff->cw; ++cx) {
            uint32_t sum = 0;
            uint32_t n = 0;
            for (int y = cy * ff->cell; y < std::min(blank.h, (cy + 1) * ff->cell); ++y) {
                for (int x = cx * ff->cell; x < std::min(blank.w, (cx + 1) * ff->cell); ++x) {
                    sum += blank.gray[static_cast<size_t>(y) * blank.w + x];
                    ++n;
                }
            }
            ff->mean[cy * ff->cw + cx] = static_cast<uint16_t>(std::max<uint32_t>(1, sum / n));
        }
    }
}

void build_auto_background(const Frame &frame, int spread, FlatField *ff)
{
    ff->w = frame.w;
    ff->h = frame.h;
    ff->cw = (frame.w + ff->cell - 1) / ff->cell;
    ff->ch = (frame.h + ff->cell - 1) / ff->cell;
    std::vector<uint16_t> cell_max(static_cast<size_t>(ff->cw) * ff->ch, 1);
    for (int y = 0; y < frame.h; ++y) {
        const uint8_t *row = frame.gray + static_cast<size_t>(y) * frame.w;
        uint16_t *cm = cell_max.data() + static_cast<size_t>(y / ff->cell) * ff->cw;
        for (int x = 0; x < frame.w; ++x) {
            uint16_t &m = cm[x / ff->cell];
            if (row[x] > m) {
                m = row[x];
            }
        }
    }
    for (int cy = 0; cy < ff->ch; ++cy) {
        for (int cx = 0; cx < ff->cw; ++cx) {
            uint16_t m = 1;
            for (int dy = -spread; dy <= spread; ++dy) {
                const int yy = cy + dy;
                if (yy < 0 || yy >= ff->ch) {
                    continue;
                }
                for (int dx = -spread; dx <= spread; ++dx) {
                    const int xx = cx + dx;
                    if (xx >= 0 && xx < ff->cw) {
                        m = std::max(m, cell_max[static_cast<size_t>(yy) * ff->cw + xx]);
                    }
                }
            }
            ff->mean[cy * ff->cw + cx] = m;
        }
    }
}

void apply_flat_field(uint8_t *gray, int w, int h, const FlatField &ff)
{
    if (ff.mean == nullptr || ff.w != w || ff.h != h) {
        return;
    }
    // gray * 230 / background, as a gain per cell in 8.8 fixed point,
    // interpolated bilinearly between cell centres. No division per pixel.
    std::vector<int32_t> gain(static_cast<size_t>(ff.cw) * ff.ch);
    for (int i = 0; i < ff.cw * ff.ch; ++i) {
        gain[i] = (230 << 8) / std::max<int>(1, ff.mean[i]);
    }
    std::vector<int32_t> row_gain(ff.cw);
    // Per-pixel x interpolation table: left cell and weight (0..256).
    std::vector<int16_t> x_cell(w);
    std::vector<int16_t> x_weight(w);
    for (int x = 0; x < w; ++x) {
        float fx = (x + 0.5f) / ff.cell - 0.5f;
        fx = std::max(0.0f, std::min(fx, static_cast<float>(ff.cw - 1)));
        const int x0 = std::min(static_cast<int>(fx), std::max(0, ff.cw - 2));
        x_cell[x] = static_cast<int16_t>(x0);
        x_weight[x] = static_cast<int16_t>(ff.cw > 1 ? (fx - x0) * 256.0f + 0.5f : 0);
    }
    for (int y = 0; y < h; ++y) {
        float fy = (y + 0.5f) / ff.cell - 0.5f;
        fy = std::max(0.0f, std::min(fy, static_cast<float>(ff.ch - 1)));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, ff.ch - 1);
        const int ay = static_cast<int>((fy - y0) * 256.0f + 0.5f);
        for (int cx = 0; cx < ff.cw; ++cx) {
            row_gain[cx] = (gain[y0 * ff.cw + cx] * (256 - ay) + gain[y1 * ff.cw + cx] * ay) >> 8;
        }
        uint8_t *row = gray + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int c = x_cell[x];
            const int a = x_weight[x];
            const int32_t g1 = row_gain[std::min(c + 1, ff.cw - 1)];
            const int32_t g = (row_gain[c] * (256 - a) + g1 * a) >> 8;
            const int32_t v = (row[x] * g) >> 8;
            row[x] = static_cast<uint8_t>(v > 255 ? 255 : v);
        }
        if ((y & 63) == 63) {
            yield_now();
        }
    }
}

bool solve_homography(const Point src[4], const Point dst[4], double h[9])
{
    // A * [h0..h7] = b, h8 = 1.
    double a[8][9];
    for (int i = 0; i < 4; ++i) {
        const double x = src[i].x;
        const double y = src[i].y;
        const double u = dst[i].x;
        const double v = dst[i].y;
        double *r0 = a[2 * i];
        double *r1 = a[2 * i + 1];
        const double row0[9] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u};
        const double row1[9] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
        memcpy(r0, row0, sizeof(row0));
        memcpy(r1, row1, sizeof(row1));
    }
    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 8; ++r) {
            if (fabs(a[r][col]) > fabs(a[pivot][col])) {
                pivot = r;
            }
        }
        if (fabs(a[pivot][col]) < 1e-12) {
            return false;
        }
        if (pivot != col) {
            for (int k = 0; k < 9; ++k) {
                std::swap(a[col][k], a[pivot][k]);
            }
        }
        for (int r = 0; r < 8; ++r) {
            if (r == col) {
                continue;
            }
            const double factor = a[r][col] / a[col][col];
            for (int k = col; k < 9; ++k) {
                a[r][k] -= factor * a[col][k];
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        h[i] = a[i][8] / a[i][i];
    }
    h[8] = 1.0;
    return true;
}

Point apply_homography(const double h[9], float x, float y)
{
    const double w = h[6] * x + h[7] * y + h[8];
    return {static_cast<float>((h[0] * x + h[1] * y + h[2]) / w),
            static_cast<float>((h[3] * x + h[4] * y + h[5]) / w)};
}

AlignResult align_frame(const Frame &frame, const uint8_t *template_board,
                        uint8_t *out_test, uint8_t *warp_scratch)
{
    AlignResult r;
    Point img_pt[4];
    float img_area[4];
    float mean_side = 0;
    if (!find_fiducials(frame, r, img_pt, img_area, &mean_side)) {
        return r;
    }
    if (!choose_orientation(img_pt, img_area, mean_side, template_board,
                            [&](float x, float y) -> uint8_t {
                                return bilinear(frame, x, y) > r.frame_threshold ? 1 : 0;
                            },
                            r)) {
        return r;
    }
    const double *best_h = r.homography;

    // 5. Resample the board with a margin, bilinear. Float, with the
    //    homography terms stepped along each row (no double math per pixel).
    yield_now();
    {
        const HomographyF hf(best_h);
        const float *m = hf.h;
        for (int wy = 0; wy < kWarpSize; ++wy) {
            const float by = static_cast<float>(wy - kShiftRadius);
            const float bx0 = static_cast<float>(-kShiftRadius);
            float nu = m[0] * bx0 + m[1] * by + m[2];
            float nv = m[3] * bx0 + m[4] * by + m[5];
            float dw = m[6] * bx0 + m[7] * by + m[8];
            uint8_t *row = warp_scratch + static_cast<size_t>(wy) * kWarpSize;
            for (int wx = 0; wx < kWarpSize; ++wx) {
                const float inv = 1.0f / dw;
                const float v = bilinear(frame, nu * inv, nv * inv);
                row[wx] = static_cast<uint8_t>(v + 0.5f);
                nu += m[0];
                nv += m[3];
                dw += m[6];
            }
            if ((wy & 63) == 63) {
                yield_now();
            }
        }
    }

    // 6. Board threshold from the board area only, and sharpness.
    uint32_t bhist[256] = {};
    double lap = 0;
    for (int y = kShiftRadius; y < kShiftRadius + kBoardPx; ++y) {
        const uint8_t *row = warp_scratch + static_cast<size_t>(y) * kWarpSize;
        for (int x = kShiftRadius; x < kShiftRadius + kBoardPx; ++x) {
            bhist[row[x]]++;
            lap += abs(4 * row[x] - row[x - 1] - row[x + 1] - row[x - kWarpSize] - row[x + kWarpSize]);
        }
    }
    r.board_threshold = otsu_threshold(bhist);
    r.sharpness = static_cast<float>(lap / (static_cast<double>(kBoardPx) * kBoardPx));
    const uint8_t thr = r.board_threshold;

    // 7. Shift search against the template. Threshold the resampled board once
    //    (in place: 0/1), then search all shifts on every 4th pixel and refine
    //    the best ones on every 2nd pixel.
    yield_now();
    for (size_t i = 0, n = static_cast<size_t>(kWarpSize) * kWarpSize; i < n; ++i) {
        warp_scratch[i] = warp_scratch[i] > thr ? 1 : 0;
    }
    shift_search(warp_scratch, template_board, r, out_test);
    r.ok = true;
    snprintf(r.message, sizeof(r.message), "aligned");
    return r;
}

void rgb565_to_gray(const uint8_t *rgb565, int w, int h, int scale, uint8_t *gray)
{
    const int gw = w / scale;
    const int gh = h / scale;
    const int n = scale * scale;
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            int sum = 0;
            for (int dy = 0; dy < scale; ++dy) {
                const uint8_t *p = rgb565 + (static_cast<size_t>(gy * scale + dy) * w + gx * scale) * 2;
                for (int dx = 0; dx < scale; ++dx, p += 2) {
                    int r, g, b;
                    unpack565(p, &r, &g, &b);
                    sum += (77 * r + 150 * g + 29 * b) >> 8;
                }
            }
            gray[static_cast<size_t>(gy) * gw + gx] = static_cast<uint8_t>(sum / n);
        }
        if ((gy & 63) == 63) {
            yield_now();
        }
    }
}

namespace {
AlignResult align_color_once(const Frame &gray_small, const ColorFrame &color,
                             const uint8_t *template_board, int t_red, int t_green,
                             uint8_t *out_test, uint8_t *warp_r, uint8_t *warp_g)
{
    AlignResult r;
    Point img_pt[4];
    float img_area[4];
    float mean_side = 0;
    if (!find_fiducials(gray_small, r, img_pt, img_area, &mean_side)) {
        return r;
    }
    // Gray-copy pixel centres -> full-resolution pixel positions.
    const float s = static_cast<float>(color.scale);
    for (int d = 0; d < 4; ++d) {
        img_pt[d] = {img_pt[d].x * s + (s - 1) * 0.5f, img_pt[d].y * s + (s - 1) * 0.5f};
        img_area[d] *= s * s;
    }
    mean_side *= s;
    const LightGain lg(color.light, color.scale);

    // Thresholds for the orientation search. Given levels (a test capture
    // after its template) are used as they are; otherwise, for each of the 8
    // ways to match the corner squares, fit the levels that best reproduce the
    // reference on a coarse grid, and keep the best orientation's levels.
    constexpr int kCoarse = 64;
    int tr = t_red;
    int tg = t_green;
    if (tr < 0 || tg < 0) {
        Fit best;
        for (int o = 0; o < 8; ++o) {
            const int rot = o & 3;
            const bool mirror = o >= 4;
            Point src[4];
            for (int d = 0; d < 4; ++d) {
                const int corner = mirror ? ((rot - d) % 4 + 4) % 4 : (rot + d) % 4;
                src[d] = fiducial_board_position(corner);
            }
            double h[9];
            if (!solve_homography(src, img_pt, h)) {
                continue;
            }
            const HomographyF hf(h);
            ThresholdFit fit;
            for (int gy = 0; gy < kCoarse; ++gy) {
                const int by = gy * kBoardPx / kCoarse + kBoardPx / (2 * kCoarse);
                for (int gx = 0; gx < kCoarse; ++gx) {
                    const int bx = gx * kBoardPx / kCoarse + kBoardPx / (2 * kCoarse);
                    const Point p = hf.map(static_cast<float>(bx), static_cast<float>(by));
                    const Rg v = sample_rg(color, lg, p.x, p.y);
                    fit.add(static_cast<int>(v.r + 0.5f), static_cast<int>(v.g + 0.5f),
                            template_board[by * kBoardPx + bx]);
                }
            }
            const Fit f = fit.solve();
            if (f.mismatch < best.mismatch) {
                best = f;
            }
            yield_now();
        }
        if (best.t_red < 0) {
            snprintf(r.message, sizeof(r.message), "homography failed for every orientation");
            return r;
        }
        tr = best.t_red;
        tg = best.t_green;
    }
    if (!choose_orientation(img_pt, img_area, mean_side, template_board,
                            [&](float x, float y) -> uint8_t {
                                const Rg v = sample_rg(color, lg, x, y);
                                return no_copper(static_cast<int>(v.r + 0.5f),
                                                 static_cast<int>(v.g + 0.5f), tr, tg);
                            },
                            r, 25)) {
        return r;
    }

    // Resample red and green with a margin.
    yield_now();
    {
        const HomographyF hf(r.homography);
        for (int wy = 0; wy < kWarpSize; ++wy) {
            const float by = static_cast<float>(wy - kShiftRadius);
            for (int wx = 0; wx < kWarpSize; ++wx) {
                const Point p = hf.map(static_cast<float>(wx - kShiftRadius), by);
                const Rg v = sample_rg(color, lg, p.x, p.y);
                warp_r[static_cast<size_t>(wy) * kWarpSize + wx] = static_cast<uint8_t>(v.r + 0.5f);
                warp_g[static_cast<size_t>(wy) * kWarpSize + wx] = static_cast<uint8_t>(v.g + 0.5f);
            }
            if ((wy & 31) == 31) {
                yield_now();
            }
        }
    }

    // White-balance check: paper just outside the board, between the corner squares.
    {
        const HomographyF hf(r.homography);
        double sum[3] = {};
        int n = 0;
        for (int i = 0; i < 64; ++i) {
            const float t = 100.0f + i * (kBoardPx - 200.0f) / 63.0f;
            const Point pts[4] = {hf.map(t, -20.0f), hf.map(t, kBoardPx + 20.0f),
                                  hf.map(-20.0f, t), hf.map(kBoardPx + 20.0f, t)};
            for (const Point &p : pts) {
                if (p.x < 0 || p.y < 0 || p.x >= color.w - 1 || p.y >= color.h - 1) {
                    continue;
                }
                int cr, cg, cb;
                unpack565(color.rgb565 + (static_cast<size_t>(p.y) * color.w + static_cast<size_t>(p.x)) * 2,
                          &cr, &cg, &cb);
                const float k = lg.at(p.x, p.y);
                sum[0] += k * cr;
                sum[1] += k * cg;
                sum[2] += k * cb;
                ++n;
            }
        }
        for (int c = 0; c < 3; ++c) {
            r.paper_rgb[c] = n ? static_cast<float>(sum[c] / n) : 0.0f;
        }
    }

    // Refit the levels on the whole board against the reference (or keep the
    // given ones), then binarize in place into warp_r: 1 = no copper.
    if (t_red < 0 || t_green < 0) {
        ThresholdFit fit;
        for (int y = 0; y < kBoardPx; ++y) {
            const uint8_t *rr = warp_r + static_cast<size_t>(y + kShiftRadius) * kWarpSize + kShiftRadius;
            const uint8_t *gg = warp_g + static_cast<size_t>(y + kShiftRadius) * kWarpSize + kShiftRadius;
            const uint8_t *tt = template_board + static_cast<size_t>(y) * kBoardPx;
            for (int x = 0; x < kBoardPx; ++x) {
                fit.add(rr[x], gg[x], tt[x]);
            }
            if ((y & 63) == 63) {
                yield_now();
            }
        }
        const Fit f = fit.solve();
        tr = f.t_red;
        tg = f.t_green;
    } else {
        tr = t_red;
        tg = t_green;
    }
    r.t_red = tr;
    r.t_green = tg;
    r.board_threshold = static_cast<uint8_t>(tr);
    double lap = 0;
    for (int y = kShiftRadius; y < kShiftRadius + kBoardPx; ++y) {
        const uint8_t *row = warp_g + static_cast<size_t>(y) * kWarpSize;
        for (int x = kShiftRadius; x < kShiftRadius + kBoardPx; ++x) {
            lap += abs(4 * row[x] - row[x - 1] - row[x + 1] - row[x - kWarpSize] - row[x + kWarpSize]);
        }
    }
    r.sharpness = static_cast<float>(lap / (static_cast<double>(kBoardPx) * kBoardPx));
    for (size_t i = 0, n = static_cast<size_t>(kWarpSize) * kWarpSize; i < n; ++i) {
        warp_r[i] = no_copper(warp_r[i], warp_g[i], tr, tg);
    }
    yield_now();
    shift_search(warp_r, template_board, r, out_test);
    r.ok = true;
    snprintf(r.message, sizeof(r.message), "aligned (color)");
    return r;
}
}  // namespace

// A degenerate threshold fit (a level at the bottom of its range: one class
// everywhere) means the light correction saturated the colors, as with a
// bright phone photo whose board fills most of the frame. Retry without it and
// keep whichever result matches the reference better.
AlignResult align_frame_color(const Frame &gray_small, const ColorFrame &color,
                              const uint8_t *template_board, int t_red, int t_green,
                              uint8_t *out_test, uint8_t *warp_r, uint8_t *warp_g)
{
    AlignResult r = align_color_once(gray_small, color, template_board, t_red, t_green, out_test,
                                     warp_r, warp_g);
    const bool fitted = t_red < 0 || t_green < 0;
    if (!r.ok || !fitted || color.light == nullptr || (r.t_red > 3 && r.t_green > 3)) {
        return r;
    }
    ColorFrame raw = color;
    raw.light = nullptr;
    AlignResult r2 = align_color_once(gray_small, raw, template_board, t_red, t_green, out_test,
                                      warp_r, warp_g);
    r2.light_retry = true;
    if (r2.ok && static_cast<int64_t>(r2.shift_mismatch) * r.shift_samples <
                     static_cast<int64_t>(r.shift_mismatch) * r2.shift_samples) {
        return r2;
    }
    r = align_color_once(gray_small, color, template_board, t_red, t_green, out_test, warp_r,
                         warp_g);
    r.light_retry = true;
    return r;
}

// Full-board mode: the phone has already mapped the photo to board pixels, so
// there are no corner squares to find. The region is read straight from the
// RGB565 image (kWarpSize x kWarpSize at x_off, y_off: the 640 board plus a
// kShiftRadius margin), then the same copper rule, level fit and shift search
// as align_frame_color run on it.
AlignResult align_rectified_color(const uint8_t *rgb565, int w, int h, int x_off, int y_off,
                                  const uint8_t *template_board, int t_red, int t_green,
                                  uint8_t *out_test, uint8_t *warp_r, uint8_t *warp_g)
{
    AlignResult r;
    if (x_off < 0 || y_off < 0 || x_off + kWarpSize > w || y_off + kWarpSize > h) {
        snprintf(r.message, sizeof(r.message), "region %dx%d at (%d,%d) is outside the %dx%d image",
                 kWarpSize, kWarpSize, x_off, y_off, w, h);
        return r;
    }
    for (int wy = 0; wy < kWarpSize; ++wy) {
        const uint8_t *p = rgb565 + (static_cast<size_t>(y_off + wy) * w + x_off) * 2;
        for (int wx = 0; wx < kWarpSize; ++wx, p += 2) {
            int cr, cg, cb;
            unpack565(p, &cr, &cg, &cb);
            warp_r[static_cast<size_t>(wy) * kWarpSize + wx] = static_cast<uint8_t>(cr);
            warp_g[static_cast<size_t>(wy) * kWarpSize + wx] = static_cast<uint8_t>(cg);
        }
    }
    int tr = t_red;
    int tg = t_green;
    if ((tr < 0 || tg < 0) && template_board == nullptr) {
        snprintf(r.message, sizeof(r.message), "no template and no copper levels");
        return r;
    }
    if (tr < 0 || tg < 0) {
        ThresholdFit fit;
        for (int y = 0; y < kBoardPx; ++y) {
            const uint8_t *rr = warp_r + static_cast<size_t>(y + kShiftRadius) * kWarpSize + kShiftRadius;
            const uint8_t *gg = warp_g + static_cast<size_t>(y + kShiftRadius) * kWarpSize + kShiftRadius;
            const uint8_t *tt = template_board + static_cast<size_t>(y) * kBoardPx;
            for (int x = 0; x < kBoardPx; ++x) {
                fit.add(rr[x], gg[x], tt[x]);
            }
            if ((y & 63) == 63) {
                yield_now();
            }
        }
        const Fit f = fit.solve();
        tr = f.t_red;
        tg = f.t_green;
    }
    r.t_red = tr;
    r.t_green = tg;
    r.board_threshold = static_cast<uint8_t>(std::max(0, tr));
    double lap = 0;
    for (int y = kShiftRadius; y < kShiftRadius + kBoardPx; ++y) {
        const uint8_t *row = warp_g + static_cast<size_t>(y) * kWarpSize;
        for (int x = kShiftRadius; x < kShiftRadius + kBoardPx; ++x) {
            lap += abs(4 * row[x] - row[x - 1] - row[x + 1] - row[x - kWarpSize] - row[x + kWarpSize]);
        }
    }
    r.sharpness = static_cast<float>(lap / (static_cast<double>(kBoardPx) * kBoardPx));
    for (size_t i = 0, n = static_cast<size_t>(kWarpSize) * kWarpSize; i < n; ++i) {
        warp_r[i] = no_copper(warp_r[i], warp_g[i], tr, tg);
    }
    yield_now();
    if (template_board != nullptr) {
        shift_search(warp_r, template_board, r, out_test);
    } else {   // no reference (custom board template): the centre, unshifted
        for (int y = 0; y < kBoardPx; ++y) {
            memcpy(out_test + static_cast<size_t>(y) * kBoardPx,
                   warp_r + static_cast<size_t>(y + kShiftRadius) * kWarpSize + kShiftRadius, kBoardPx);
        }
    }
    r.board_side_px = static_cast<float>(kBoardPx);
    r.orientation = 0;
    r.ok = true;
    snprintf(r.message, sizeof(r.message), "region aligned (color, rectified by the phone)");
    return r;
}

namespace {
// One pass of a separable min (erode) or max (dilate) over a kBoardSize
// square, along rows (horizontal) or columns, edges clamped.
void morph_pass(const uint8_t *src, uint8_t *dst, int radius, bool horizontal, bool take_max)
{
    constexpr int N = kBoardPx;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            uint8_t v = take_max ? 0 : 1;
            for (int k = -radius; k <= radius; ++k) {
                int xx = horizontal ? x + k : x;
                int yy = horizontal ? y : y + k;
                xx = xx < 0 ? 0 : xx >= N ? N - 1 : xx;
                yy = yy < 0 ? 0 : yy >= N ? N - 1 : yy;
                const uint8_t s = src[yy * N + xx];
                v = take_max ? (v | s) : (v & s);
            }
            dst[y * N + x] = v;
        }
    }
}
}  // namespace

int snap_to_template(uint8_t *test, const uint8_t *temp, int radius, uint8_t *a, uint8_t *b)
{
    constexpr int N = kBoardPx;
    for (int i = 0; i < N * N; ++i) {
        a[i] = static_cast<uint8_t>((test[i] ^ temp[i]) & 1);
    }
    morph_pass(a, b, radius, true, false);
    morph_pass(b, a, radius, false, false);
    yield_now();
    morph_pass(a, b, radius, true, true);
    morph_pass(b, a, radius, false, true);
    int changed = 0;
    for (int i = 0; i < N * N; ++i) {
        const uint8_t v = static_cast<uint8_t>(temp[i] ^ a[i]);
        changed += v != test[i];
        test[i] = v;
    }
    return changed;
}

}  // namespace live
}  // namespace pcb
