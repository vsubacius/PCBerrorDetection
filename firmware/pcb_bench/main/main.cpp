// Benchmark mode for the gated tile cascade on a Seeed XIAO ESP32-S3 Sense.
//
// Every number this project reports for the chip comes from here. The app:
//
//   1. records a memory baseline before anything is allocated;
//   2. loads the int8 .espdl student and runs dl::Model::test(), which compares
//      on-device output against the PC values ESP-PPQ embedded in the model --
//      the PC-vs-device parity check the experiment plan requires;
//   3. calls dl::Model::profile() for per-layer latency and a memory breakdown;
//   4. runs every embedded *real* DeepPCB validation board (models/boards.bin,
//      written by tools/make_boards.py) with the gate off and then on, timing
//      image access, gate, Stage-2 inference and postprocessing separately;
//   5. scores the chip's own predictions exactly as eval/metrics.py does
//      (defect-level recall, (tile, class) TP/FP/ignored, clean-board false
//      alarms) and counts how many (tile, class) decisions differ from the PC
//      int8 model;
//   6. reports peak (minimum-free) internal SRAM and PSRAM.
//
// The gate is a *runtime* switch, deliberately: the experiment plan requires
// `reference` and `gate_only` to differ in nothing but the gate, so both rows
// come from one firmware binary and one model file.
//
// Accuracy here is on 10 boards only. It is a smoke test that the deployed
// model behaves like the PC model, not a reported result.

#include <inttypes.h>
#include <stdio.h>

#include <algorithm>

#include "board.hpp"
#include "boards.hpp"
#include "camera.hpp"
#include "live.hpp"
#include "phone.hpp"
#ifndef PCB_PHONE
#define PCB_PHONE 0
#endif
#ifndef PCB_FULLBOARD
#define PCB_FULLBOARD 0
#endif
#if PCB_FULLBOARD
#include "fullboard.hpp"
#endif
#include <stdarg.h>
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "dl_model_base.hpp"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gate.hpp"

namespace {

const char *TAG = "pcb_bench";

// Gate threshold on the eroded-XOR count. Selected on the validation fold in
// Python, never here. The gate fires when score > threshold.
constexpr int kGateThreshold = 5;
// Full-board build: radius of the photo noise filter on the test region
// (live::snap_to_template; 2 = 5x5 opening of the XOR with the template).
constexpr int kSnapRadius = 2;

const char *kClassNames[pcb::kNumClasses] = {"open", "short", "mousebite",
                                             "spur", "copper", "pin-hole"};

// PKU mode reuses the 6-output head; slot 6 is missing_hole instead of
// pin-hole (data/pku.py). The blob header says which dataset it holds.
bool is_pku(const pcb::BoardSet &set) { return set.header->dataset == 'P'; }
void apply_dataset_names(const pcb::BoardSet &set) {
    kClassNames[5] = is_pku(set) ? "missing_hole" : "pin-hole";
}

// Both files are embedded in .rodata by main/CMakeLists.txt. The symbol is
// "_binary_" + filename with dots replaced by underscores + "_start"/"_end".
extern "C" const uint8_t boards_bin_start[] asm("_binary_boards_bin_start");
extern "C" const uint8_t boards_bin_end[] asm("_binary_boards_bin_end");

// --- model variants ---------------------------------------------------------
// The normal builds hold one model (student_c2.espdl) whose thresholds and
// input mode come from the boards.bin header. The ablation build
// (PCB_DATASET=pku_ablation) holds five, each with its own input mode and
// thresholds; 'm' picks the current one and 'c' / 'a' run all of them.
struct Variant {
    const char *key;        // short id written to every result record
    const char *label;      // what it is, for the table
    const uint8_t *start;
    const uint8_t *end;
    char rep;               // input mode A / B / C
    bool system_gate;       // whether this row of the table uses the gate
    const float *thresholds;
    bool matches_blob;      // boards.bin's PC int8 expectations are for this model
};

#ifdef PCB_ABLATION
#define PCB_MODEL_SYMBOLS(m)                                                     \
    extern "C" const uint8_t m##_start[] asm("_binary_" #m "_espdl_start");     \
    extern "C" const uint8_t m##_end[] asm("_binary_" #m "_espdl_end");
PCB_MODEL_SYMBOLS(m_dkd)
PCB_MODEL_SYMBOLS(m_hkd)
PCB_MODEL_SYMBOLS(m_nokd)
PCB_MODEL_SYMBOLS(m_inb)
PCB_MODEL_SYMBOLS(m_base)
#include "variants.inc"
const Variant kVariants[] = {
    {"full", "gate + defect-aware KD student, input C (our system)", m_dkd_start, m_dkd_end,
     'C', true, kThr_m_dkd, true},
    {"hinton_kd", "gate + Hinton KD student, input C (prior KD)", m_hkd_start, m_hkd_end,
     'C', true, kThr_m_hkd, false},
    {"no_kd", "gate + student without KD, input C", m_nokd_start, m_nokd_end, 'C', true,
     kThr_m_nokd, false},
    {"input_b", "gate + student without KD, input B (test+template)", m_inb_start, m_inb_end,
     'B', true, kThr_m_inb, false},
    {"baseline", "naive baseline: test image only (input A), no gate, no KD", m_base_start,
     m_base_end, 'A', false, kThr_m_base, false},
};
constexpr int kNumVariants = sizeof(kVariants) / sizeof(kVariants[0]);
const Variant &variant(int v, const pcb::BoardSet &) { return kVariants[v]; }
#else
extern "C" const uint8_t model_espdl_start[] asm("_binary_student_c2_espdl_start");
extern "C" const uint8_t model_espdl_end[] asm("_binary_student_c2_espdl_end");
constexpr int kNumVariants = 1;
const Variant &variant(int, const pcb::BoardSet &set)
{
    static Variant v;
    v = {"deployed", "gate + deployed student", model_espdl_start, model_espdl_end,
         static_cast<char>(set.header->representation), true, set.header->thresholds_logit,
         true};
    return v;
}
#endif

int g_variant = 0;   // the current variant ('m')

dl::Model *load_model(const Variant &v)
{
    return new dl::Model(reinterpret_cast<const char *>(v.start),
                         fbs::MODEL_LOCATION_IN_FLASH_RODATA);
}

// The blob's PC int8 expectations belong to one model only; for the others
// the parity check is switched off rather than reported against the wrong model.
pcb::BlobBoardMeta meta_for(const Variant &v, const pcb::BlobBoardMeta &m)
{
    pcb::BlobBoardMeta copy = m;
    if (!v.matches_blob) {
        copy.has_expect = 0;
    }
    return copy;
}

// --- machine-readable results: one "@@RESULT {json}" line per test --------
// tools/monitor.py appends each record to live/results/<kind>.csv and
// live/results/results.jsonl. Field names are the CSV column names.
struct Record {
    char buf[2048];
    int n = 0;
    bool first = true;

    explicit Record(const char *kind)
    {
        n = snprintf(buf, sizeof(buf), "{\"kind\":\"%s\",\"uptime_s\":%.1f", kind,
                     esp_timer_get_time() / 1e6);
    }
    void add(const char *key, double v)
    {
        if (v != v || v > 1e300 || v < -1e300) {   // NaN / inf are not valid JSON
            n += snprintf(buf + n, sizeof(buf) - n, ",\"%s\":null", key);
        } else {
            n += snprintf(buf + n, sizeof(buf) - n, ",\"%s\":%.6g", key, v);
        }
    }
    void add_int(const char *key, long long v)
    {
        n += snprintf(buf + n, sizeof(buf) - n, ",\"%s\":%lld", key, v);
    }
    void add_str(const char *key, const char *v)
    {
        n += snprintf(buf + n, sizeof(buf) - n, ",\"%s\":\"%s\"", key, v);
    }
    void add_memory()
    {
        add_int("sram_free_min_bytes", heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
        add_int("psram_free_min_bytes", heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
        add_int("sram_peak_used_bytes",
                heap_caps_get_total_size(MALLOC_CAP_INTERNAL)
                    - heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
        add_int("psram_peak_used_bytes",
                heap_caps_get_total_size(MALLOC_CAP_SPIRAM)
                    - heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
    }
    void emit()
    {
        if (n < static_cast<int>(sizeof(buf)) - 2) {
            buf[n++] = '}';
            buf[n] = 0;
        }
        printf("@@RESULT %s\n", buf);
        fflush(stdout);
    }
};

struct StageTiming {
    int64_t fetch_us = 0;   // reaching the tile's pixels
    int64_t gate_us = 0;    // Stage-1 eroded-XOR gate
    int64_t fill_us = 0;    // quantising the tile into the model input
    int64_t infer_us = 0;   // Stage-2 int8 inference
    int64_t post_us = 0;    // dequantise + threshold
    int tiles_run = 0;
    int tiles_skipped = 0;
    int boards = 0;

    int64_t total_us() const
    {
        return fetch_us + gate_us + fill_us + infer_us + post_us;
    }

    void add(const StageTiming &o)
    {
        fetch_us += o.fetch_us;
        gate_us += o.gate_us;
        fill_us += o.fill_us;
        infer_us += o.infer_us;
        post_us += o.post_us;
        tiles_run += o.tiles_run;
        tiles_skipped += o.tiles_skipped;
        boards += o.boards;
    }
};

void log_memory(const char *label)
{
    ESP_LOGI(TAG,
             "%-22s internal free %7u (min %7u)  psram free %8u (min %8u)",
             label,
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
             static_cast<unsigned>(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM)));
}

// Quantise one tile into the model's int8 input buffer.
//
// ESP-DL runs Conv and the pooling operators in NHWC, so a 2-channel input is
// interleaved per pixel, not planar. Pixels are 0/1, so the float->int8
// conversion collapses to a two-entry lookup table.
//   mode A: [test]   mode B: [test, template]   mode C: [test, test XOR template]
void fill_input(int8_t *dst, const int8_t quant[2], char rep,
                const uint8_t *test_tile, const uint8_t *temp_tile, int stride,
                int tile)
{
    for (int y = 0; y < tile; ++y) {
        const uint8_t *test_row = test_tile + static_cast<size_t>(y) * stride;
        const uint8_t *temp_row = temp_tile + static_cast<size_t>(y) * stride;
        if (rep == 'A') {
            int8_t *out = dst + static_cast<size_t>(y) * tile;
            for (int x = 0; x < tile; ++x) {
                out[x] = quant[test_row[x]];
            }
        } else if (rep == 'B') {
            int8_t *out = dst + static_cast<size_t>(y) * tile * 2;
            for (int x = 0; x < tile; ++x) {
                out[2 * x + 0] = quant[test_row[x]];
                out[2 * x + 1] = quant[temp_row[x]];
            }
        } else {
            int8_t *out = dst + static_cast<size_t>(y) * tile * 2;
            for (int x = 0; x < tile; ++x) {
                out[2 * x + 0] = quant[test_row[x]];
                out[2 * x + 1] = quant[test_row[x] ^ temp_row[x]];
            }
        }
    }
}

struct RunConfig {
    char rep;
    const float *thresholds;   // logit space, from the blob
};

// One pass over a board's 25 tiles. `gate_enabled` is the only thing that
// differs between the `reference` and `gate_only` rows of the run matrix.
StageTiming run_board(dl::Model *model, const RunConfig &cfg,
                      const pcb::Board &board, uint8_t *gate_scratch,
                      bool gate_enabled, pcb::BoardOutput *out,
                      float logits_out[pcb::kTilesPerBoard][pcb::kNumClasses])
{
    StageTiming timing;
    timing.boards = 1;

    dl::TensorBase *input = model->get_inputs().begin()->second;
    dl::TensorBase *output = model->get_outputs().begin()->second;
    int8_t *input_data = input->get_element_ptr<int8_t>();

    const int input_exponent = static_cast<int>(input->exponent);
    const int8_t quant[2] = {
        dl::quantize<int8_t>(0.0f, DL_RESCALE(input_exponent)),
        dl::quantize<int8_t>(1.0f, DL_RESCALE(input_exponent)),
    };
    const float output_scale = DL_SCALE(static_cast<int>(output->exponent));

    for (int index = 0; index < pcb::kTilesPerBoard; ++index) {
        out->fired[index] = 0;
        out->ran[index] = false;

        int64_t mark = esp_timer_get_time();
        const size_t offset = pcb::tile_offset(index);
        const uint8_t *test_tile = board.test + offset;
        const uint8_t *temp_tile = board.temp + offset;
        timing.fetch_us += esp_timer_get_time() - mark;

        if (gate_enabled) {
            mark = esp_timer_get_time();
            const int score = pcb::gate_score(test_tile, temp_tile, pcb::kBoardSize,
                                              pcb::kTileSize, pcb::kGateRadius,
                                              gate_scratch);
            timing.gate_us += esp_timer_get_time() - mark;
            if (!pcb::gate_fires(score, kGateThreshold)) {
                // A skipped tile produces no predictions at all. Any defect it
                // held is lost, and the reported recall carries that loss.
                timing.tiles_skipped++;
                continue;
            }
        }

        mark = esp_timer_get_time();
        fill_input(input_data, quant, cfg.rep, test_tile, temp_tile,
                   pcb::kBoardSize, pcb::kTileSize);
        timing.fill_us += esp_timer_get_time() - mark;

        mark = esp_timer_get_time();
        model->run();
        timing.infer_us += esp_timer_get_time() - mark;
        timing.tiles_run++;

        mark = esp_timer_get_time();
        const int8_t *logits = output->get_element_ptr<int8_t>();
        uint8_t fired = 0;
        for (int c = 0; c < pcb::kNumClasses; ++c) {
            const float logit = dl::dequantize(logits[c], output_scale);
            if (logits_out != nullptr) {
                logits_out[index][c] = logit;
            }
            if (logit > cfg.thresholds[c]) {
                fired |= static_cast<uint8_t>(1u << c);
            }
        }
        out->fired[index] = fired;
        out->ran[index] = true;
        timing.post_us += esp_timer_get_time() - mark;
    }
    return timing;
}

// Per-detection detail for one board (gate off): what fired, and what it was.
// `ref` names what expect_mask came from and `self` names this run: in the
// benchmark that is the PC int8 model vs the chip; in live mode it is the
// stored image vs the camera image.
void log_board_detail(const pcb::BlobBoardMeta &meta, const pcb::BoardOutput &out,
                      const float logits[pcb::kTilesPerBoard][pcb::kNumClasses],
                      const char *ref = "PC int8", const char *self = "chip")
{
    for (int t = 0; t < pcb::kTilesPerBoard; ++t) {
        for (int c = 0; c < pcb::kNumClasses; ++c) {
            const uint8_t bit = static_cast<uint8_t>(1u << c);
            if (!(out.fired[t] & bit)) {
                continue;
            }
            const char *kind = (meta.y_mask[t] & bit)        ? "TP"
                               : (meta.ignore_mask[t] & bit) ? "ignored"
                                                             : "FP";
            const bool ref_fired = meta.expect_mask[t] & bit;
            ESP_LOGI(TAG, "    tile %2d  %-9s logit %+6.2f  %-7s%s%s%s", t,
                     kClassNames[c], logits[t][c], kind,
                     meta.has_expect && !ref_fired ? "  (" : "",
                     meta.has_expect && !ref_fired ? ref : "",
                     meta.has_expect && !ref_fired ? " did NOT fire)" : "");
        }
        if (meta.has_expect) {
            const uint8_t missing = meta.expect_mask[t] & static_cast<uint8_t>(~out.fired[t]);
            for (int c = 0; c < pcb::kNumClasses; ++c) {
                if (missing & (1u << c)) {
                    ESP_LOGW(TAG, "    tile %2d  %-9s logit %+6.2f  %s fired, %s did not",
                             t, kClassNames[c], logits[t][c], ref, self);
                }
            }
        }
    }
    for (uint32_t d = 0; d < meta.n_defects && d < pcb::kMaxDefects; ++d) {
        const pcb::BlobDefect &def = meta.defects[d];
        bool found = false;
        for (int t = 0; t < pcb::kTilesPerBoard; ++t) {
            if ((def.tile_mask & (1u << t)) && (out.fired[t] & (1u << def.cls))) {
                found = true;
            }
        }
        if (!found) {
            ESP_LOGI(TAG, "    MISSED  %-9s (qualifying tile mask 0x%07" PRIx32 ")",
                     kClassNames[def.cls], def.tile_mask);
        }
    }
}

void report_timing(const char *label, const StageTiming &t)
{
    const int tiles = pcb::kTilesPerBoard * t.boards;
    const double per_board = t.boards ? static_cast<double>(t.total_us()) / t.boards / 1000.0 : 0.0;
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "--- timing: %s (%d boards, %d tiles) ---", label, t.boards, tiles);
    ESP_LOGI(TAG, "  tiles run %d, skipped %d (%.1f%% of tiles skipped)",
             t.tiles_run, t.tiles_skipped, tiles ? 100.0 * t.tiles_skipped / tiles : 0.0);
    ESP_LOGI(TAG, "  fetch  %9" PRId64 " us", t.fetch_us);
    ESP_LOGI(TAG, "  gate   %9" PRId64 " us  (%.1f us/tile)", t.gate_us,
             tiles ? static_cast<double>(t.gate_us) / tiles : 0.0);
    ESP_LOGI(TAG, "  fill   %9" PRId64 " us", t.fill_us);
    ESP_LOGI(TAG, "  infer  %9" PRId64 " us  (%.2f ms per run tile)", t.infer_us,
             t.tiles_run ? static_cast<double>(t.infer_us) / t.tiles_run / 1000.0 : 0.0);
    ESP_LOGI(TAG, "  post   %9" PRId64 " us", t.post_us);
    ESP_LOGI(TAG, "  TOTAL  %9" PRId64 " us  => %.2f ms per board", t.total_us(), per_board);
}

void report_score(const char *label, const pcb::Score &s)
{
    const int fired = s.true_positives + s.false_positives;
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "--- accuracy: %s ---", label);
    ESP_LOGI(TAG, "  defects found %d / %d  (recall %.1f%%; %d lost to gate, %d unreachable)",
             s.n_found, s.n_defects,
             s.n_defects ? 100.0 * s.n_found / s.n_defects : 0.0,
             s.n_lost_to_gate, s.n_unreachable);
    for (int c = 0; c < pcb::kNumClasses; ++c) {
        ESP_LOGI(TAG, "    %-9s %d / %d", kClassNames[c], s.per_class_found[c],
                 s.per_class_defects[c]);
    }
    ESP_LOGI(TAG, "  (tile,class) firings: TP %d  FP %d  ignored %d  -> precision %.1f%%",
             s.true_positives, s.false_positives, s.ignored_firings,
             fired ? 100.0 * s.true_positives / fired : 0.0);
    ESP_LOGI(TAG, "  clean boards with any alarm: %d / %d",
             s.clean_boards_with_alarm, s.clean_boards);
    if (s.parity_checked) {
        ESP_LOGI(TAG, "  decisions differing from PC int8: %d / %d",
                 s.parity_mismatch, s.parity_checked);
    }
}

}  // namespace

// One full benchmark. Everything it allocates is freed before it returns, so
// app_main can run it again and again.
void run_benchmark(int variant_index = g_variant)
{
    ESP_LOGI(TAG, "PCB defect cascade benchmark -- real DeepPCB boards, gate radius %d, "
                  "gate threshold %d", pcb::kGateRadius, kGateThreshold);
    log_memory("baseline");

    pcb::BoardSet set;
    const size_t blob_size = static_cast<size_t>(boards_bin_end - boards_bin_start);
    if (!pcb::parse_board_blob(boards_bin_start, blob_size, &set)) {
        ESP_LOGE(TAG, "models/boards.bin is missing or malformed (%u bytes); "
                      "rerun tools/make_boards.py", static_cast<unsigned>(blob_size));
        return;
    }
    apply_dataset_names(set);
    const Variant &var = variant(variant_index, set);
    const RunConfig cfg = {var.rep, var.thresholds};
    ESP_LOGI(TAG, "dataset: %s", is_pku(set) ? "PKU-Market-PCB" : "DeepPCB");
    ESP_LOGI(TAG, "model variant %d/%d: %s -- %s", variant_index, kNumVariants, var.key, var.label);
    ESP_LOGI(TAG, "%u boards, input mode %c (%u channels), thresholds (logit) "
                  "%.3f %.3f %.3f %.3f %.3f %.3f",
             static_cast<unsigned>(set.header->n_boards), cfg.rep,
             static_cast<unsigned>(cfg.rep == 'A' ? 1 : 2),
             cfg.thresholds[0], cfg.thresholds[1], cfg.thresholds[2],
             cfg.thresholds[3], cfg.thresholds[4], cfg.thresholds[5]);

    pcb::Board board = {};
    if (!pcb::alloc_board(&board)) {
        ESP_LOGE(TAG, "could not allocate a 640x640 board pair in PSRAM; "
                      "is CONFIG_SPIRAM enabled?");
        return;
    }
    log_memory("after board alloc");

    auto *model = load_model(var);
    log_memory("after model load");

    // The model's input must match the variant's input mode.
    dl::TensorBase *input = model->get_inputs().begin()->second;
    const int model_channels = input->shape.back();   // NHWC
    if (model_channels != (cfg.rep == 'A' ? 1 : 2)) {
        ESP_LOGE(TAG, "model expects %d input channels but input mode %c has %d",
                 model_channels, cfg.rep, cfg.rep == 'A' ? 1 : 2);
        delete model;
        pcb::free_board(&board);
        return;
    }

    // Parity: device output vs the PC values ESP-PPQ embedded in the model.
    if (model->test() == ESP_OK) {
        ESP_LOGI(TAG, "dl::Model::test() PASSED -- device matches PC int8 output");
    } else {
        ESP_LOGE(TAG, "dl::Model::test() FAILED -- device and PC int8 disagree. "
                      "Do not trust any accuracy number until this passes.");
    }

    // Per-layer latency and the memory breakdown.
    model->profile();

    auto *gate_scratch = static_cast<uint8_t *>(
        heap_caps_malloc(pcb::gate_scratch_bytes(), MALLOC_CAP_INTERNAL));
    if (gate_scratch == nullptr) {
        ESP_LOGE(TAG, "could not allocate %u bytes of gate scratch",
                 static_cast<unsigned>(pcb::gate_scratch_bytes()));
        return;
    }

    static float logits[pcb::kTilesPerBoard][pcb::kNumClasses];
    pcb::BoardOutput out;

    // Warm-up pass (caches, lazy allocations) -- not timed.
    pcb::unpack_board(set, 0, board);
    run_board(model, cfg, board, gate_scratch, false, &out, nullptr);

    StageTiming time_off, time_on;
    pcb::Score score_off, score_on;

    for (uint32_t b = 0; b < set.header->n_boards; ++b) {
        const pcb::BlobBoardMeta meta = meta_for(var, set.meta[b]);
        pcb::unpack_board(set, static_cast<int>(b), board);

        const StageTiming t_off = run_board(model, cfg, board, gate_scratch, false,
                                            &out, logits);
        const pcb::Score s_off = pcb::score_board(meta, out);
        ESP_LOGI(TAG, "");
        ESP_LOGI(TAG, "board %-10s %-9s gate OFF: found %d/%d defects, TP %d FP %d "
                      "ign %d, PC mismatches %d/%d, %.1f ms",
                 meta.name, meta.is_clean ? "(clean)" : "", s_off.n_found,
                 s_off.n_defects, s_off.true_positives, s_off.false_positives,
                 s_off.ignored_firings, s_off.parity_mismatch, s_off.parity_checked,
                 t_off.total_us() / 1000.0);
        log_board_detail(meta, out, logits);

        const StageTiming t_on = run_board(model, cfg, board, gate_scratch, true,
                                           &out, nullptr);
        const pcb::Score s_on = pcb::score_board(meta, out);
        ESP_LOGI(TAG, "  gate ON: ran %d/25 tiles, found %d/%d defects (%d lost to gate), "
                      "FP %d, %.1f ms",
                 t_on.tiles_run, s_on.n_found, s_on.n_defects, s_on.n_lost_to_gate,
                 s_on.false_positives, t_on.total_us() / 1000.0);
        {
            Record rec("bench_board");
            rec.add_str("variant", var.key);
            rec.add_int("board_index", static_cast<int>(b));
            rec.add_str("board", meta.name);
            rec.add_int("clean", meta.is_clean);
            rec.add_int("defects", s_off.n_defects);
            rec.add_int("off_found", s_off.n_found);
            rec.add_int("off_tp", s_off.true_positives);
            rec.add_int("off_fp", s_off.false_positives);
            rec.add_int("off_ignored", s_off.ignored_firings);
            rec.add_int("off_decisions_differ_from_pc_int8", s_off.parity_mismatch);
            rec.add("off_ms", t_off.total_us() / 1000.0);
            rec.add_int("on_tiles_run", t_on.tiles_run);
            rec.add_int("on_found", s_on.n_found);
            rec.add_int("on_lost_to_gate", s_on.n_lost_to_gate);
            rec.add_int("on_fp", s_on.false_positives);
            rec.add("on_ms", t_on.total_us() / 1000.0);
            rec.add("on_gate_ms", t_on.gate_us / 1000.0);
            rec.emit();
        }

        // Let the idle task run between boards (outside every timed region),
        // so the task watchdog does not fire during the long benchmark.
        vTaskDelay(1);

        time_off.add(t_off);
        time_on.add(t_on);
        score_off.add(s_off);
        score_on.add(s_on);
    }

    report_score("gate OFF (all 25 tiles)", score_off);
    report_score("gate ON (eroded XOR)", score_on);
    report_timing("gate OFF (all 25 tiles)", time_off);
    report_timing("gate ON (eroded XOR)", time_on);

    const double off_ms = time_off.boards ? time_off.total_us() / 1000.0 / time_off.boards : 0.0;
    const double on_ms = time_on.boards ? time_on.total_us() / 1000.0 / time_on.boards : 0.0;
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "gate speedup %.2fx (%.2f ms -> %.2f ms per board)",
             on_ms > 0.0 ? off_ms / on_ms : 0.0, off_ms, on_ms);

    log_memory("final");
    ESP_LOGI(TAG, "PEAK internal SRAM used %u bytes, PSRAM used %u bytes",
             static_cast<unsigned>(heap_caps_get_total_size(MALLOC_CAP_INTERNAL)
                                   - heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_total_size(MALLOC_CAP_SPIRAM)
                                   - heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM)));
    {
        auto add_timing = [](Record &rec, const char *p, const StageTiming &t) {
            char k[48];
            const int tiles = pcb::kTilesPerBoard * t.boards;
            snprintf(k, sizeof(k), "%s_ms_per_board", p);
            rec.add(k, t.boards ? t.total_us() / 1000.0 / t.boards : 0.0);
            snprintf(k, sizeof(k), "%s_infer_ms_per_tile", p);
            rec.add(k, t.tiles_run ? t.infer_us / 1000.0 / t.tiles_run : 0.0);
            snprintf(k, sizeof(k), "%s_fill_ms_per_tile", p);
            rec.add(k, t.tiles_run ? t.fill_us / 1000.0 / t.tiles_run : 0.0);
            snprintf(k, sizeof(k), "%s_gate_ms_per_tile", p);
            rec.add(k, tiles ? t.gate_us / 1000.0 / tiles : 0.0);
            snprintf(k, sizeof(k), "%s_tiles_run", p);
            rec.add_int(k, t.tiles_run);
            snprintf(k, sizeof(k), "%s_tiles_skipped", p);
            rec.add_int(k, t.tiles_skipped);
        };
        auto add_score = [](Record &rec, const char *p, const pcb::Score &sc) {
            char k[48];
            snprintf(k, sizeof(k), "%s_recall", p);
            rec.add(k, sc.n_defects ? static_cast<double>(sc.n_found) / sc.n_defects : 0.0);
            snprintf(k, sizeof(k), "%s_found", p);
            rec.add_int(k, sc.n_found);
            snprintf(k, sizeof(k), "%s_lost_to_gate", p);
            rec.add_int(k, sc.n_lost_to_gate);
            snprintf(k, sizeof(k), "%s_tp", p);
            rec.add_int(k, sc.true_positives);
            snprintf(k, sizeof(k), "%s_fp", p);
            rec.add_int(k, sc.false_positives);
            snprintf(k, sizeof(k), "%s_precision", p);
            const int fired = sc.true_positives + sc.false_positives;
            rec.add(k, fired ? static_cast<double>(sc.true_positives) / fired : 0.0);
            snprintf(k, sizeof(k), "%s_clean_boards_with_alarm", p);
            rec.add_int(k, sc.clean_boards_with_alarm);
            snprintf(k, sizeof(k), "%s_decisions_differ_from_pc_int8", p);
            rec.add_int(k, sc.parity_mismatch);
            snprintf(k, sizeof(k), "%s_decisions_checked", p);
            rec.add_int(k, sc.parity_checked);
        };
        Record rec("bench_summary");
        rec.add_str("variant", var.key);
        rec.add_str("input_mode", var.rep == 'C' ? "C" : var.rep == 'B' ? "B" : "A");
        rec.add_int("system_gate", var.system_gate);
        rec.add_int("boards", time_off.boards);
        rec.add_int("defects", score_off.n_defects);
        rec.add_int("clean_boards", score_off.clean_boards);
        add_score(rec, "off", score_off);
        add_score(rec, "on", score_on);
        add_timing(rec, "off", time_off);
        add_timing(rec, "on", time_on);
        rec.add("gate_speedup", on_ms > 0.0 ? off_ms / on_ms : 0.0);
        rec.add_int("model_flash_bytes", var.end - var.start);
        rec.add_int("cpu_mhz", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
        rec.add_memory();
        rec.emit();
    }

    heap_caps_free(gate_scratch);
    delete model;
    pcb::free_board(&board);
    ESP_LOGI(TAG, "benchmark complete");
}

// ================================================================ live mode
//
// Commands arrive as single characters over the USB serial port (type the
// letter and press Enter in tools/monitor.py). The camera looks at a printed
// sheet from tools/make_prints.py; the operator types the board number shown
// on the sheet, then 'c' to capture. The stored copy of the same board gives
// the template, the labels, and a reference result to compare with.

namespace {

struct LiveState {
    pcb::BoardSet set;
    RunConfig cfg = {};
    dl::Model *model = nullptr;
    pcb::Board board = {};
    uint8_t *gate_scratch = nullptr;
    uint8_t *frame = nullptr;        // last captured frame (largest size)
    int frame_w = 0;
    int frame_h = 0;
    uint8_t *warp = nullptr;         // live::kWarpSize^2
    uint8_t *refine_scratch = nullptr;   // 640x640, local alignment refinement
    uint16_t *flat_cells = nullptr;  // recorded blank-paper flat field
    pcb::live::FlatField flat;
    bool flat_valid = false;
    int selected = 0;
    bool camera_ok = false;

    // Color path (PKU boards): the camera delivers RGB565, the board is
    // binarized with the PKU copper rule, and the printed template can be
    // captured with the camera to serve as the reference ("t").
    bool color = false;
    uint8_t *warp_g = nullptr;       // live::kWarpSize^2, green plane
    uint8_t *live_temp = nullptr;    // 640x640 0/1, template captured by the camera
    int live_temp_board = -1;        // board the captured template belongs to
    int live_t_red = -1;             // copper thresholds of the captured template
    int live_t_green = -1;
    const uint8_t *rgb = nullptr;    // held color frame (driver buffer) between begin/end
    int rgb_w = 0;
    int rgb_h = 0;
    int gray_scale = 1;              // rgb pixels per g.frame pixel
    uint16_t *auto_cells = nullptr;  // automatic light correction, kept for the color sampler
    pcb::live::FlatField auto_ff;
    const pcb::live::FlatField *light = nullptr;   // the correction used on the last frame
};

LiveState g;

// --- image dumps: "@@IMG name w h gray|bit nbytes", base64 lines, "@@END crc32" ---
//
// The camera driver prints warnings ("cam_hal: ...") straight to the console
// from its own task, so they can land inside the base64 lines. tools/monitor.py
// removes them, and checks the byte count and the CRC32 (same as zlib.crc32).

uint32_t crc32(const uint8_t *data, size_t n)
{
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        ready = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

void base64_stream(const uint8_t *data, size_t n)
{
    static const char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char line[80];
    int pos = 0;
    int lines = 0;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = i + 1 < n ? data[i + 1] : 0;
        const uint32_t b2 = i + 2 < n ? data[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        line[pos++] = kTable[(v >> 18) & 63];
        line[pos++] = kTable[(v >> 12) & 63];
        line[pos++] = i + 1 < n ? kTable[(v >> 6) & 63] : '=';
        line[pos++] = i + 2 < n ? kTable[v & 63] : '=';
        if (pos >= 76) {
            line[pos++] = '\n';
            fwrite(line, 1, pos, stdout);
            pos = 0;
            // A full-size frame takes several seconds to send. Let the idle
            // task run now and then, or the task watchdog fires and prints its
            // report straight into the middle of the image data.
            if (++lines % 128 == 0) {
                fflush(stdout);
                vTaskDelay(1);
            }
        }
    }
    if (pos > 0) {
        line[pos++] = '\n';
        fwrite(line, 1, pos, stdout);
    }
}

void dump_gray(const char *name, const uint8_t *gray, int w, int h)
{
    printf("@@IMG %s %d %d gray %d\n", name, w, h, w * h);
    base64_stream(gray, static_cast<size_t>(w) * h);
    printf("@@END %08" PRIx32 "\n", crc32(gray, static_cast<size_t>(w) * h));
    fflush(stdout);
}

// 640x640 0/1 bytes -> packed bits (MSB first) in chunks.
void dump_board(const char *name, const uint8_t *board01)
{
    constexpr int kBytes = pcb::kBoardSize * pcb::kBoardSize / 8;
    static uint8_t packed[kBytes];
    for (int i = 0; i < kBytes; ++i) {
        const uint8_t *p = board01 + static_cast<size_t>(i) * 8;
        packed[i] = static_cast<uint8_t>((p[0] << 7) | (p[1] << 6) | (p[2] << 5) | (p[3] << 4) |
                                         (p[4] << 3) | (p[5] << 2) | (p[6] << 1) | p[7]);
    }
    printf("@@IMG %s %d %d bit %d\n", name, pcb::kBoardSize, pcb::kBoardSize, kBytes);
    base64_stream(packed, kBytes);
    printf("@@END %08" PRIx32 "\n", crc32(packed, kBytes));
    fflush(stdout);
}

// --- commands ---

void print_help()
{
    printf("\n");
    printf("=============================== PCB live test ===============================\n");
    if (g.color) {
        printf(" COLOR mode (PKU): real PCB photos; camera template %s\n",
               g.live_temp_board >= 0 ? "captured" : "not captured yet (t)");
    }
#if PCB_PHONE
    printf(" PHONE build: the OV3660 is off. Join Wi-Fi \"%s\" (password %s) and open\n"
           " http://192.168.4.1 on the phone. Results print here and on the phone.\n",
           pcb::phone::kSsid, pcb::phone::kPassword);
#endif
    printf(" camera: %s, %s%s\n", g.camera_ok ? pcb::camera::sensor_name() : "NOT FOUND",
           g.camera_ok ? pcb::camera::size(pcb::camera::current_size()).name : "-",
           g.flat_valid ? ", flat field recorded" : ", automatic light correction");
    printf(" boards on the printed sheets (type the number):\n");
    for (uint32_t i = 0; i < g.set.header->n_boards; ++i) {
        const pcb::BlobBoardMeta &m = g.set.meta[i];
        printf("   %u  %-10s %s%s\n", static_cast<unsigned>(i), m.name,
               m.is_clean ? "clean (template printed)" : "defective",
               static_cast<int>(i) == g.selected ? "   <-- selected" : "");
    }
    printf(" commands (type, then Enter):\n");
    printf("   0-9  select the board that is under the camera\n");
    if (g.color) {
        printf("   t    capture the TEMPLATE sheet of the selected board (do this first)\n");
        printf("   c    capture the TEST sheet and test it against the captured template\n");
    } else {
        printf("   c    capture and test the selected board\n");
    }
    printf("   v    live view on the PC screen; in the view: %sc = capture, 0-9 = board, Enter = stop\n",
           g.color ? "t = template, " : "");
    printf("   p    save a full-quality preview frame\n");
    printf("   w    record a blank white sheet as the flat field;  x  forget it\n");
    printf("   r    next camera resolution\n");
    printf("   b    run the stored-image benchmark (no camera), current model\n");
    if (kNumVariants > 1) {
        printf("   a    run the stored-image benchmark for ALL %d models (no camera)\n", kNumVariants);
        printf("   m    next model (energy test e uses it; c always runs all of them)\n");
        for (int v = 0; v < kNumVariants; ++v) {
            printf("        %c %-9s %s\n", v == g_variant ? '>' : ' ', variant(v, g.set).key,
                   variant(v, g.set).label);
        }
    }
    printf("   e    energy test: 30 s running, 30 s idle (read a USB power meter)\n");
    if (PCB_PHONE && g.color) {
        printf("   phone camera: join Wi-Fi \"%s\" (password %s), open http://192.168.4.1\n",
               pcb::phone::kSsid, pcb::phone::kPassword);
    }
    printf("   h    this help\n");
    printf("==============================================================================\n");
    fflush(stdout);
}

double g_last_capture_ms = 0;

// Phone camera (phone.cpp): while a phone photo is being processed, capture
// takes the uploaded RGB565 frame instead of the OV3660, and a short summary
// is collected for the phone.
bool g_from_phone = false;
bool g_force_stored = false;     // phone "skip the template": compare with the stored one
pcb::phone::Job g_phone_job;
char g_phone_reply[2560];
int g_phone_reply_n = 0;

void phone_note(const char *fmt, ...)
{
    if (!g_from_phone || g_phone_reply_n >= static_cast<int>(sizeof(g_phone_reply)) - 2) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(g_phone_reply + g_phone_reply_n,
                            sizeof(g_phone_reply) - g_phone_reply_n, fmt, ap);
    va_end(ap);
    if (n > 0) {
        g_phone_reply_n = std::min(g_phone_reply_n + n, static_cast<int>(sizeof(g_phone_reply)) - 1);
    }
}

// Color mode: the frame stays in the camera driver until release_color().
void release_color()
{
    if (g.rgb != nullptr) {
        if (!g_from_phone) {
            pcb::camera::capture_color_end();
        }
        g.rgb = nullptr;
    }
}

bool capture_frame(bool keep_color = false)
{
    const int64_t t0 = esp_timer_get_time();
    if (g.color) {
        release_color();
        if (g_from_phone) {
            g.rgb = g_phone_job.rgb565;
            g.rgb_w = g_phone_job.w;
            g.rgb_h = g_phone_job.h;
        } else if (!pcb::camera::capture_color_begin(&g.rgb, &g.rgb_w, &g.rgb_h)) {
            g.rgb = nullptr;
            return false;
        }
        // The gray copy is at most 800 px wide (it only has to find the corner squares).
        g.gray_scale = (g.rgb_w + 799) / 800;
        g.frame_w = g.rgb_w / g.gray_scale;
        g.frame_h = g.rgb_h / g.gray_scale;
        pcb::live::rgb565_to_gray(g.rgb, g.rgb_w, g.rgb_h, g.gray_scale, g.frame);
        if (!keep_color) {
            release_color();
        }
        g_last_capture_ms = (esp_timer_get_time() - t0) / 1000.0;
        ESP_LOGI(TAG, "captured %dx%d color in %.0f ms (%s)", g.rgb_w, g.rgb_h, g_last_capture_ms,
                 g_from_phone ? "phone photo" : "OV3660");
        return true;
    }
    if (!pcb::camera::capture(g.frame, &g.frame_w, &g.frame_h)) {
        return false;
    }
    g_last_capture_ms = (esp_timer_get_time() - t0) / 1000.0;
    ESP_LOGI(TAG, "captured %dx%d in %.0f ms", g.frame_w, g.frame_h, g_last_capture_ms);
    return true;
}

void normalize_frame()
{
    if (g.flat_valid && g.flat.w == g.frame_w && g.flat.h == g.frame_h) {
        pcb::live::apply_flat_field(g.frame, g.frame_w, g.frame_h, g.flat);
        g.light = &g.flat;
        return;
    }
    // Automatic: paper brightness from the frame itself.
    static uint16_t cells[(1600 / 32 + 1) * (1200 / 32 + 1)];
    pcb::live::FlatField &ff = g.auto_ff;
    ff.cell = 32;
    ff.mean = cells;
    const pcb::live::Frame f = {g.frame, g.frame_w, g.frame_h};
    pcb::live::build_auto_background(f, 3, &ff);
    pcb::live::apply_flat_field(g.frame, g.frame_w, g.frame_h, ff);
    g.light = &ff;
}

void command_flat_field()
{
    if (!g.camera_ok || !capture_frame()) {
        return;
    }
    g.flat.cell = 16;
    g.flat.mean = g.flat_cells;
    const pcb::live::Frame f = {g.frame, g.frame_w, g.frame_h};
    pcb::live::build_flat_field(f, &g.flat);
    uint16_t lo = 65535, hi = 0;
    for (int i = 0; i < g.flat.cw * g.flat.ch; ++i) {
        lo = std::min(lo, g.flat.mean[i]);
        hi = std::max(hi, g.flat.mean[i]);
    }
    g.flat_valid = true;
    ESP_LOGI(TAG, "flat field recorded at %dx%d: paper brightness %u (darkest) .. %u (brightest)",
             g.frame_w, g.frame_h, lo, hi);
    if (hi < 80) {
        ESP_LOGW(TAG, "the blank sheet is very dark -- add light, or the camera is covered");
    }
}

void command_preview()
{
    if (!g.camera_ok || !capture_frame()) {
        return;
    }
    dump_gray("preview", g.frame, g.frame_w, g.frame_h);
}

// --- live view: JPEG frames as "@@IMG live w h jpeg nbytes" until a key ---

int64_t g_view_start = 0;

// What the last key in the view asked for.
enum class ViewKey { kNone, kCapture, kTemplate, kStop };
ViewKey g_view_key = ViewKey::kNone;
uint8_t g_view_last = '\n';

bool view_should_stop()
{
    uint8_t ch;
    while (usb_serial_jtag_read_bytes(&ch, 1, 0) > 0) {
        if (ch == '\r') {
            continue;
        }
        const uint8_t last = g_view_last;
        g_view_last = ch;
        if (ch == '\n') {
            if (last == '\n') {   // an empty line: Enter alone stops the view
                g_view_key = ViewKey::kStop;
                return true;
            }
            continue;
        }
        if (ch == 'c') {
            g_view_key = ViewKey::kCapture;
            return true;
        }
        if (ch == 't' && g.color) {
            g_view_key = ViewKey::kTemplate;
            return true;
        }
        if (ch == 'q') {
            g_view_key = ViewKey::kStop;
            return true;
        }
        if (ch >= '0' && ch <= '9' && ch - '0' < static_cast<int>(g.set.header->n_boards)) {
            g.selected = ch - '0';
            ESP_LOGI(TAG, "selected board %d (%s)", g.selected, g.set.meta[g.selected].name);
        }
    }
    if (esp_timer_get_time() - g_view_start > 180LL * 1000 * 1000) {   // 3 min limit
        g_view_key = ViewKey::kStop;
        return true;
    }
    return false;
}

bool view_send_frame(const uint8_t *jpeg, size_t n, int w, int h)
{
    printf("@@IMG live %d %d jpeg %u board=%d\n", w, h, static_cast<unsigned>(n), g.selected);
    base64_stream(jpeg, n);
    printf("@@END %08" PRIx32 "\n", crc32(jpeg, n));
    fflush(stdout);
    vTaskDelay(1);   // idle task / watchdog
    return true;
}

void command_capture();
void command_template();

void drain_input()
{
    uint8_t junk;
    while (usb_serial_jtag_read_bytes(&junk, 1, pdMS_TO_TICKS(50)) > 0) {
    }
}

void command_view()
{
    if (!g.camera_ok) {
        ESP_LOGE(TAG, "no camera");
        return;
    }
    ESP_LOGI(TAG, "live view at %s. In the view: c = capture and test, 0-9 = pick the "
                  "board, Enter or q = stop (stops by itself after 3 min)",
             pcb::camera::size(pcb::camera::current_size()).name);
    for (;;) {
        // Drop the Enter typed after the last command, or it would count as a key.
        drain_input();
        g_view_last = '\n';
        g_view_key = ViewKey::kNone;
        g_view_start = esp_timer_get_time();
        const int frames = pcb::camera::stream_jpeg(view_send_frame, view_should_stop);
        const double secs = (esp_timer_get_time() - g_view_start) / 1e6;
        ESP_LOGI(TAG, "live view: %d frames in %.0f s (%.1f per second)", frames, secs,
                 secs > 0 ? frames / secs : 0.0);
        if (g_view_key == ViewKey::kTemplate) {
            command_template();
        } else if (g_view_key == ViewKey::kCapture) {
            command_capture();
        } else {
            break;
        }
        ESP_LOGI(TAG, "back to the live view (c = capture again, Enter = stop)");
    }
    ESP_LOGI(TAG, "live view stopped");
}

void command_capture()
{
    if (!g.camera_ok && !g_from_phone) {
        ESP_LOGE(TAG, "no camera");
        return;
    }
    const int index = g.selected;
    const pcb::BlobBoardMeta &meta = g.set.meta[index];
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "######## live test: board %d (%s, %s) ########", index, meta.name,
             meta.is_clean ? "clean" : "defective");

    if (!capture_frame(true)) {
        return;
    }
    vTaskDelay(1);
    int64_t t = esp_timer_get_time();
    normalize_frame();
    const double normalize_ms = (esp_timer_get_time() - t) / 1000.0;
    const bool cam_template = g.color && g.live_temp_board == index && !g_force_stored;
    if (g.color && !cam_template) {
        ESP_LOGW(TAG, "no camera template for board %d yet: comparing with the stored PC "
                      "template. For the demo, put the TEMPLATE sheet under the camera and "
                      "type t first.", index);
    }

    // The stored copy of the same board: its template is the alignment
    // reference; its test image is scored after the live passes.
    pcb::unpack_board(g.set, index, g.board);

    // Align the frame to the template; board.test becomes the live image.
    t = esp_timer_get_time();
    const pcb::live::Frame f = {g.frame, g.frame_w, g.frame_h};
    pcb::live::AlignResult a;
    if (g.color) {
        pcb::live::ColorFrame cf;
        cf.rgb565 = g.rgb;
        cf.w = g.rgb_w;
        cf.h = g.rgb_h;
        cf.scale = g.gray_scale;
        cf.light = g.light;
        a = pcb::live::align_frame_color(f, cf, cam_template ? g.live_temp : g.board.temp,
                                         cam_template ? g.live_t_red : -1,
                                         cam_template ? g.live_t_green : -1,
                                         g.board.test, g.warp, g.warp_g);
        release_color();
        if (cam_template) {
            memcpy(g.board.temp, g.live_temp, static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize);
        }
    } else {
        a = pcb::live::align_frame(f, g.board.temp, g.board.test, g.warp);
    }
    const double align_ms = (esp_timer_get_time() - t) / 1000.0;
    vTaskDelay(1);
    ESP_LOGI(TAG, "light correction %.0f ms (%s), alignment %.0f ms", normalize_ms,
             g.flat_valid ? "recorded flat field" : "automatic", align_ms);
    ESP_LOGI(TAG, "frame threshold %u, %d dark blobs, %d square-ish", a.frame_threshold,
             a.n_blobs, a.n_candidates);
    if (!a.ok) {
        phone_note("ALIGNMENT FAILED: %s\nTip: fill the photo with ONE sheet, centred, all 4 "
                   "corner squares in view, no glare.\n", a.message);
        ESP_LOGE(TAG, "ALIGNMENT FAILED: %s", a.message);
        ESP_LOGE(TAG, "type p to save a preview frame and check the view");
        return;
    }
    ESP_LOGI(TAG, "corner squares at (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f); "
                  "board is %.0f camera px wide (%.2f camera px per board px)",
             a.fiducial[0].x, a.fiducial[0].y, a.fiducial[1].x, a.fiducial[1].y,
             a.fiducial[2].x, a.fiducial[2].y, a.fiducial[3].x, a.fiducial[3].y,
             a.board_side_px, a.board_side_px / pcb::live::kBoardPx);
    ESP_LOGI(TAG, "orientation %d%s: %d of %d coarse samples differ from template "
                  "(next best orientation %d)",
             a.orientation & 3, a.orientation >= 4 ? " mirrored" : "", a.coarse_mismatch,
             a.coarse_samples, a.coarse_second);
    if (g.color) {
        ESP_LOGI(TAG, "copper thresholds red %d green %d (%s), paper RGB %.0f/%.0f/%.0f, "
                      "sharpness %.1f, shift (%d,%d), %.2f%% of pixels differ from the %s template",
                 a.t_red, a.t_green, cam_template ? "from the camera template" : "Otsu on this frame",
                 a.paper_rgb[0], a.paper_rgb[1], a.paper_rgb[2], a.sharpness, a.shift_x,
                 a.shift_y, 100.0 * a.shift_mismatch / a.shift_samples,
                 cam_template ? "camera" : "stored");
        if (a.light_retry) {
            ESP_LOGW(TAG, "the color fit collapsed with light correction; retried without it");
        }
    } else {
        ESP_LOGI(TAG, "board threshold %u, sharpness %.1f, shift (%d,%d), %.2f%% of pixels "
                      "differ from template after shift",
                 a.board_threshold, a.sharpness, a.shift_x, a.shift_y,
                 100.0 * a.shift_mismatch / a.shift_samples);
    }
    if (a.board_side_px < 0.45f * pcb::live::kBoardPx) {
        ESP_LOGW(TAG, "board is small in the frame (%.0f px): use a higher resolution (r)",
                 a.board_side_px);
    }

    // Local refinement: per-tile shifts against the template remove what the
    // four corner squares leave (a square slightly mis-measured, lens distortion).
    t = esp_timer_get_time();
    const pcb::live::LocalRefine lr = pcb::live::refine_local(
        g.board.test, cam_template ? g.live_temp : g.board.temp, g.refine_scratch);
    const double refine_ms = (esp_timer_get_time() - t) / 1000.0;
    vTaskDelay(1);
    ESP_LOGI(TAG, "local refinement %.0f ms: %.2f%% -> %.2f%% of pixels differ from the template, "
                  "largest tile shift %d px", refine_ms, lr.before_pct, lr.after_pct, lr.max_shift);
    if (lr.after_pct > 6.0f) {
        ESP_LOGW(TAG, "still %.1f%% of pixels differ: expect false alarms. Check focus, light "
                      "(no shadows) and that all 4 corner squares are well inside the frame",
                 lr.after_pct);
    }

    // Camera error: live image vs the stored test image of the same board.
    const uint8_t *packed_test = g.set.images + static_cast<size_t>(index) * 2 * pcb::kPackedImageBytes;
    int pixel_err = 0;
    for (int i = 0; i < pcb::kBoardSize * pcb::kBoardSize; ++i) {
        const uint8_t bit = (packed_test[i >> 3] >> (7 - (i & 7))) & 1u;
        pixel_err += bit != g.board.test[i];
    }

    // Live passes: every model variant on the same aligned camera image
    // (one variant in the normal builds), gate off and gate on.
    struct VariantRun {
        pcb::Score off, on, ref;
        pcb::Score flt;          // after the photo noise filter (extra row; -1 defects = not run)
        StageTiming t_off, t_on;
        pcb::BoardOutput out_off;
        int changed = 0;
    };
    static VariantRun runs[kNumVariants];
    static float logits[pcb::kTilesPerBoard][pcb::kNumClasses];
    for (int v = 0; v < kNumVariants; ++v) {
        const Variant &var = variant(v, g.set);
        dl::Model *model = v == g_variant ? g.model : load_model(var);
        const RunConfig cfg = {var.rep, var.thresholds};
        const pcb::BlobBoardMeta mv = meta_for(var, meta);
        pcb::BoardOutput out_on;
        VariantRun &r = runs[v];
        r.t_off = run_board(model, cfg, g.board, g.gate_scratch, false, &r.out_off, logits);
        r.off = pcb::score_board(mv, r.out_off);
        if (v == g_variant) {
            ESP_LOGI(TAG, "---- result (%s) ----", var.key);
            log_board_detail(mv, r.out_off, logits, "stored image", "live");
        }
        vTaskDelay(1);
        r.t_on = run_board(model, cfg, g.board, g.gate_scratch, true, &out_on, nullptr);
        r.on = pcb::score_board(mv, out_on);
        if (model != g.model) {
            delete model;
        }
        vTaskDelay(1);
    }

    // Extra pass: the same models after the photo noise filter
    // (live::snap_to_template, as in the full-board build). The numbers above
    // are unchanged; this adds one row per model on the phone page.
    const bool do_filter = g.color && g.warp_g != nullptr && g.refine_scratch != nullptr;
    if (do_filter) {
        const size_t n = static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize;
        memcpy(g.refine_scratch, g.board.test, n);
        const int changed = pcb::live::snap_to_template(g.board.test, g.board.temp, kSnapRadius,
                                                        g.warp, g.warp_g);
        ESP_LOGI(TAG, "photo noise filter: %.2f%% of test pixels set back to the template",
                 100.0 * changed / n);
        for (int v = 0; v < kNumVariants; ++v) {
            const Variant &var = variant(v, g.set);
            dl::Model *model = v == g_variant ? g.model : load_model(var);
            const RunConfig cfg = {var.rep, var.thresholds};
            pcb::BoardOutput out_f;
            run_board(model, cfg, g.board, g.gate_scratch, var.system_gate, &out_f, nullptr);
            runs[v].flt = pcb::score_board(meta_for(var, meta), out_f);
            if (model != g.model) {
                delete model;
            }
            vTaskDelay(1);
        }
        memcpy(g.board.test, g.refine_scratch, n);
    }

    ESP_LOGI(TAG, "pixels different from the stored image: %d (%.2f%%)", pixel_err,
             100.0 * pixel_err / (pcb::kBoardSize * pcb::kBoardSize));

    char name[32];
    snprintf(name, sizeof(name), "board%d_live", index);
    dump_board(name, g.board.test);
    if (cam_template) {
        snprintf(name, sizeof(name), "board%d_camtemplate", index);
        dump_board(name, g.live_temp);
    }
    pcb::unpack_board(g.set, index, g.board);
    snprintf(name, sizeof(name), "board%d_stored", index);
    dump_board(name, g.board.test);

    // Reference passes: the same variants on the stored (no camera) image.
    for (int v = 0; v < kNumVariants; ++v) {
        const Variant &var = variant(v, g.set);
        dl::Model *model = v == g_variant ? g.model : load_model(var);
        const RunConfig cfg = {var.rep, var.thresholds};
        pcb::BoardOutput ref_out;
        run_board(model, cfg, g.board, g.gate_scratch, false, &ref_out, nullptr);
        VariantRun &r = runs[v];
        r.ref = pcb::score_board(meta_for(var, meta), ref_out);
        r.changed = 0;
        for (int tile = 0; tile < pcb::kTilesPerBoard; ++tile) {
            r.changed += __builtin_popcount(r.out_off.fired[tile] ^ ref_out.fired[tile]);
        }
        if (model != g.model) {
            delete model;
        }
        vTaskDelay(1);
    }

    ESP_LOGI(TAG, "%-9s | camera: found  FP | camera+gate: tiles found  FP | stored: found  FP | ms off/on",
             "model");
    phone_note("Board %d (%s), %s template, %.1f%% pixels differ after alignment\n"
               "model      found  false alarms  (stored image: found, false)\n",
               index, meta.is_clean ? "clean" : "defective", cam_template ? "camera" : "stored",
               lr.after_pct);
    for (int v = 0; v < kNumVariants; ++v) {
        const VariantRun &r = runs[v];
        const bool use_gate = variant(v, g.set).system_gate;
        const pcb::Score &sc = use_gate ? r.on : r.off;
        phone_note("%-10s %d/%d    %3d           (%d/%d, %d)\n", variant(v, g.set).key,
                   sc.n_found, sc.n_defects, sc.false_positives, r.ref.n_found, r.ref.n_defects,
                   r.ref.false_positives);
    }
    if (do_filter) {
        phone_note("\nWith the photo noise filter (thin edge outlines ignored):\n"
                   "model      found  false alarms\n");
        for (int v = 0; v < kNumVariants; ++v) {
            const VariantRun &r = runs[v];
            phone_note("%-10s %d/%d    %3d\n", variant(v, g.set).key, r.flt.n_found,
                       r.flt.n_defects, r.flt.false_positives);
        }
    }
    for (int v = 0; v < kNumVariants; ++v) {
        const VariantRun &r = runs[v];
        ESP_LOGI(TAG, "%-9s |        %2d/%-2d %3d |               %2d  %2d/%-2d %3d |        %2d/%-2d %3d | %.0f/%.0f",
                 variant(v, g.set).key, r.off.n_found, r.off.n_defects, r.off.false_positives,
                 r.t_on.tiles_run, r.on.n_found, r.on.n_defects, r.on.false_positives,
                 r.ref.n_found, r.ref.n_defects, r.ref.false_positives,
                 r.t_off.total_us() / 1000.0, r.t_on.total_us() / 1000.0);
    }
    {
        const VariantRun &r = runs[g_variant];
        ESP_LOGI(TAG, "LIVE   gate OFF: found %d/%d defects, TP %d FP %d ign %d, %.0f ms",
                 r.off.n_found, r.off.n_defects, r.off.true_positives, r.off.false_positives,
                 r.off.ignored_firings, r.t_off.total_us() / 1000.0);
        ESP_LOGI(TAG, "LIVE   gate ON : ran %d/25 tiles, found %d/%d (%d lost to gate), FP %d, %.0f ms",
                 r.t_on.tiles_run, r.on.n_found, r.on.n_defects, r.on.n_lost_to_gate,
                 r.on.false_positives, r.t_on.total_us() / 1000.0);
        ESP_LOGI(TAG, "STORED gate OFF: found %d/%d defects, TP %d FP %d ign %d",
                 r.ref.n_found, r.ref.n_defects, r.ref.true_positives, r.ref.false_positives,
                 r.ref.ignored_firings);
        ESP_LOGI(TAG, "(tile,class) decisions that changed, live vs stored: %d of 150", r.changed);
    }

    for (int v = 0; v < kNumVariants; ++v) {
        const Variant &var = variant(v, g.set);
        const VariantRun &r = runs[v];
        Record rec("live_capture");
        rec.add_str("variant", var.key);
        rec.add_str("source", g_from_phone ? "phone" : "ov3660");
        rec.add_int("system_gate", var.system_gate);
        rec.add_int("board_index", index);
        rec.add_str("board", meta.name);
        rec.add_int("clean", meta.is_clean);
        rec.add_str("camera", pcb::camera::sensor_name());
        rec.add_int("frame_w", g.color ? g.rgb_w : g.frame_w);
        rec.add_int("frame_h", g.color ? g.rgb_h : g.frame_h);
        rec.add_str("light", g.flat_valid ? "flat_field" : "auto");
        rec.add_int("color", g.color);
        rec.add_int("camera_template", cam_template);
        rec.add_int("t_red", a.t_red);
        rec.add_int("t_green", a.t_green);
        rec.add("board_camera_px", a.board_side_px * (g.color ? g.gray_scale : 1));
        rec.add("camera_px_per_board_px",
                a.board_side_px * (g.color ? g.gray_scale : 1) / pcb::live::kBoardPx);
        rec.add("sharpness", a.sharpness);
        rec.add_int("orientation", a.orientation);
        rec.add("coarse_mismatch_pct", 100.0 * a.coarse_mismatch / a.coarse_samples);
        rec.add_int("shift_x", a.shift_x);
        rec.add_int("shift_y", a.shift_y);
        rec.add("pixel_error_pct", 100.0 * pixel_err / (pcb::kBoardSize * pcb::kBoardSize));
        rec.add("refine_before_pct", lr.before_pct);
        rec.add("refine_after_pct", lr.after_pct);
        rec.add_int("refine_max_shift", lr.max_shift);
        rec.add("refine_ms", refine_ms);
        rec.add_int("defects", r.off.n_defects);
        rec.add_int("live_found", r.off.n_found);
        rec.add_int("live_tp", r.off.true_positives);
        rec.add_int("live_fp", r.off.false_positives);
        rec.add_int("live_ignored", r.off.ignored_firings);
        rec.add_int("stored_found", r.ref.n_found);
        rec.add_int("stored_tp", r.ref.true_positives);
        rec.add_int("stored_fp", r.ref.false_positives);
        rec.add_int("stored_ignored", r.ref.ignored_firings);
        rec.add_int("decisions_changed", r.changed);
        rec.add_int("gate_on_tiles_run", r.t_on.tiles_run);
        rec.add_int("gate_on_found", r.on.n_found);
        rec.add_int("gate_on_lost_to_gate", r.on.n_lost_to_gate);
        rec.add_int("gate_on_tp", r.on.true_positives);
        rec.add_int("gate_on_fp", r.on.false_positives);
        rec.add("capture_ms", g_last_capture_ms);
        rec.add("light_ms", normalize_ms);
        rec.add("align_ms", align_ms);
        rec.add("gate_off_ms", r.t_off.total_us() / 1000.0);
        rec.add("gate_off_infer_ms_per_tile",
                r.t_off.tiles_run ? r.t_off.infer_us / 1000.0 / r.t_off.tiles_run : 0.0);
        rec.add("gate_on_ms", r.t_on.total_us() / 1000.0);
        rec.add("gate_on_gate_ms", r.t_on.gate_us / 1000.0);
        rec.add_int("model_flash_bytes", var.end - var.start);
        rec.add_memory();
        rec.emit();
    }
}

// Color mode: capture the printed TEMPLATE sheet of the selected board. Its
// binarized board becomes the reference for that board's TEST sheet, and its
// copper thresholds are reused there -- the protocol the training data used
// (data/pku.py thresholds each test photo at its template's levels).
void command_template()
{
    if ((!g.camera_ok && !g_from_phone) || !g.color) {
        ESP_LOGE(TAG, "t is for color (PKU) boards with a camera");
        return;
    }
    const int index = g.selected;
    const pcb::BlobBoardMeta &meta = g.set.meta[index];
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "######## template capture: board %d (%s) ########", index, meta.name);
    if (!capture_frame(true)) {
        return;
    }
    vTaskDelay(1);
    normalize_frame();
    pcb::unpack_board(g.set, index, g.board);   // stored template: orientation reference
    const int64_t t = esp_timer_get_time();
    const pcb::live::Frame f = {g.frame, g.frame_w, g.frame_h};
    pcb::live::ColorFrame cf;
    cf.rgb565 = g.rgb;
    cf.w = g.rgb_w;
    cf.h = g.rgb_h;
    cf.scale = g.gray_scale;
    cf.light = g.light;
    const pcb::live::AlignResult a = pcb::live::align_frame_color(
        f, cf, g.board.temp, -1, -1, g.live_temp, g.warp, g.warp_g);
    release_color();
    const double align_ms = (esp_timer_get_time() - t) / 1000.0;
    if (!a.ok) {
        phone_note("TEMPLATE FAILED: %s\nTip: fill the photo with ONE sheet, centred, all 4 "
                   "corner squares in view, no glare.\n", a.message);
        ESP_LOGE(TAG, "TEMPLATE CAPTURE FAILED: %s", a.message);
        ESP_LOGE(TAG, "is the TEMPLATE sheet of board %d under the camera? (p saves a preview)", index);
        return;
    }
    const pcb::live::LocalRefine lr =
        pcb::live::refine_local(g.live_temp, g.board.temp, g.refine_scratch);
    ESP_LOGI(TAG, "local refinement: %.2f%% -> %.2f%% of pixels differ, largest tile shift %d px",
             lr.before_pct, lr.after_pct, lr.max_shift);
    int diff = 0;
    for (int i = 0; i < pcb::kBoardSize * pcb::kBoardSize; ++i) {
        diff += g.live_temp[i] != g.board.temp[i];
    }
    g.live_temp_board = index;
    g.live_t_red = a.t_red;
    g.live_t_green = a.t_green;
    ESP_LOGI(TAG, "template captured in %.0f ms: board %.0f camera px wide (%.2f camera px per "
                  "board px), orientation %d%s, copper thresholds red %d green %d, paper RGB "
                  "%.0f/%.0f/%.0f, sharpness %.1f",
             align_ms, a.board_side_px, a.board_side_px / pcb::live::kBoardPx, a.orientation & 3,
             a.orientation >= 4 ? " mirrored" : "", a.t_red, a.t_green, a.paper_rgb[0],
             a.paper_rgb[1], a.paper_rgb[2], a.sharpness);
    ESP_LOGI(TAG, "camera template vs the PC-binarized photo: %.2f%% of pixels differ",
             100.0 * diff / (pcb::kBoardSize * pcb::kBoardSize));
    if (a.board_side_px < 0.9f * pcb::live::kBoardPx) {
        ESP_LOGW(TAG, "under 0.9 camera px per board px: use a higher resolution (r) or move "
                      "the camera closer");
    }
    ESP_LOGI(TAG, "now put the TEST sheet of board %d under the camera and type c", index);
    phone_note("Template of board %d stored. %.2f camera px per board px, %.1f%% of pixels "
               "differ from the dataset template.\n", index,
               a.board_side_px * g.gray_scale / pcb::live::kBoardPx,
               100.0 * diff / (pcb::kBoardSize * pcb::kBoardSize));
    char name[32];
    snprintf(name, sizeof(name), "board%d_camtemplate", index);
    dump_board(name, g.live_temp);
    Record rec("template_capture");
    rec.add_str("source", g_from_phone ? "phone" : "ov3660");
    rec.add_int("board_index", index);
    rec.add_str("board", meta.name);
    rec.add_int("frame_w", g.rgb_w);
    rec.add_int("frame_h", g.rgb_h);
    rec.add("camera_px_per_board_px", a.board_side_px * g.gray_scale / pcb::live::kBoardPx);
    rec.add_int("t_red", a.t_red);
    rec.add_int("t_green", a.t_green);
    rec.add("vs_pc_template_pct", 100.0 * diff / (pcb::kBoardSize * pcb::kBoardSize));
    rec.add("align_ms", align_ms);
    rec.add_memory();
    rec.emit();
}

#if PCB_FULLBOARD
// --- full-board mode (PCB_DATASET=pku_full, FULL_BOARD.md) ------------------
// The phone page maps a photo of the whole printed board to board pixels and
// uploads one region at a time: a (2 x kWarpSize) x kWarpSize JPEG with the
// TEMPLATE region on the left and the TEST region on the right, each the 640
// board with a kShiftRadius margin. Here: fit the copper levels on the
// template region against the stored template, binarize both, align, then
// every model with its own gate setting, scored with the region's labels.

extern "C" const uint8_t fullboard_bin_start[] asm("_binary_fullboard_bin_start");
extern "C" const uint8_t fullboard_bin_end[] asm("_binary_fullboard_bin_end");

pcb::full::Set g_full;
uint8_t *g_full_temp = nullptr;   // 640x640 0/1: the template region as the phone saw it
char *g_full_json = nullptr;

__attribute__((format(printf, 4, 5))) int append(char *buf, size_t cap, int n, const char *fmt, ...)
{
    if (n < 0 || static_cast<size_t>(n) >= cap) {
        return n;
    }
    va_list ap;
    va_start(ap, fmt);
    const int k = vsnprintf(buf + n, cap - n, fmt, ap);
    va_end(ap);
    return k > 0 ? std::min(n + k, static_cast<int>(cap) - 1) : n;
}

[[maybe_unused]] bool full_setup()
{
    const size_t size = static_cast<size_t>(fullboard_bin_end - fullboard_bin_start);
    if (!pcb::full::parse(fullboard_bin_start, size, &g_full)) {
        ESP_LOGE(TAG, "models/pku_full/fullboard.bin is missing or malformed");
        return false;
    }
    g_full_temp = static_cast<uint8_t *>(heap_caps_malloc(
        static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize, MALLOC_CAP_SPIRAM));
    constexpr size_t kCap = 24 * 1024;
    g_full_json = static_cast<char *>(heap_caps_malloc(kCap, MALLOC_CAP_SPIRAM));
    if (g_full_temp == nullptr || g_full_json == nullptr) {
        ESP_LOGE(TAG, "full-board buffers: out of PSRAM");
        return false;
    }
    int n = append(g_full_json, kCap, 0, "{\"warp\":%d,\"margin\":%d,\"tile\":%d,\"stride\":%d,"
                   "\"classes\":[", pcb::live::kWarpSize, pcb::live::kShiftRadius, pcb::kTileSize,
                   pcb::kTileStride);
    for (int c = 0; c < pcb::kNumClasses; ++c) {
        n = append(g_full_json, kCap, n, "%s\"%s\"", c ? "," : "", kClassNames[c]);
    }
    n = append(g_full_json, kCap, n, "],\"models\":[");
    for (int v = 0; v < kNumVariants; ++v) {
        n = append(g_full_json, kCap, n, "%s{\"key\":\"%s\",\"gate\":%d,\"label\":\"%s\"}",
                   v ? "," : "", variant(v, g.set).key, variant(v, g.set).system_gate ? 1 : 0,
                   variant(v, g.set).label);
    }
    n = append(g_full_json, kCap, n, "],\"boards\":[");
    for (int b = 0; b < g_full.n; ++b) {
        const pcb::full::Board &fb = g_full.boards[b];
        const pcb::full::Header &h = *fb.header;
        n = append(g_full_json, kCap, n,
                   "%s{\"name\":\"%.4s\",\"w\":%u,\"h\":%u,\"pw\":%u,\"ph\":%u,\"fid\":%.1f,"
                   "\"off\":%.1f,\"mark\":%.1f,\"mdx\":%.1f,\"regions\":[",
                   b ? "," : "", h.board, static_cast<unsigned>(h.width),
                   static_cast<unsigned>(h.height), static_cast<unsigned>(h.photo_w),
                   static_cast<unsigned>(h.photo_h), h.fid_size, h.fid_offset, h.mark_size,
                   h.mark_dx);
        for (uint32_t r = 0; r < h.n_regions; ++r) {
            n = append(g_full_json, kCap, n, "%s[%u,%u]", r ? "," : "",
                       static_cast<unsigned>(fb.regions[2 * r]),
                       static_cast<unsigned>(fb.regions[2 * r + 1]));
        }
        n = append(g_full_json, kCap, n, "],\"tests\":[");
        for (uint32_t t = 0; t < h.n_tests; ++t) {
            const pcb::full::Test &ts = fb.tests[t];
            n = append(g_full_json, kCap, n, "%s{\"name\":\"%.31s\",\"boxes\":[", t ? "," : "",
                       ts.name);
            for (uint32_t k = 0; k < ts.n_boxes && k < pcb::full::kMaxBoxes; ++k) {
                const pcb::full::Box &bx = ts.boxes[k];
                n = append(g_full_json, kCap, n, "%s[%u,%u,%u,%u,%u]", k ? "," : "",
                           static_cast<unsigned>(bx.x1), static_cast<unsigned>(bx.y1),
                           static_cast<unsigned>(bx.x2), static_cast<unsigned>(bx.y2),
                           static_cast<unsigned>(bx.cls));
            }
            n = append(g_full_json, kCap, n, "]}");
        }
        n = append(g_full_json, kCap, n, "]}");
    }
    n = append(g_full_json, kCap, n, "]}");
    if (n >= static_cast<int>(kCap) - 1) {
        ESP_LOGE(TAG, "full-board JSON does not fit in %u bytes", static_cast<unsigned>(kCap));
        return false;
    }
    pcb::phone::set_full_json(g_full_json);
    for (int b = 0; b < g_full.n; ++b) {
        const pcb::full::Board &fb = g_full.boards[b];
        pcb::phone::set_full_template(b, fb.packed, static_cast<size_t>(fb.header->width / 8) *
                                                        fb.header->height);
    }
    for (int b = 0; b < g_full.n; ++b) {
        const pcb::full::Header &h = *g_full.boards[b].header;
        ESP_LOGI(TAG, "full board %.4s: %ux%u px, %u regions, %u test photos", h.board,
                 static_cast<unsigned>(h.width), static_cast<unsigned>(h.height),
                 static_cast<unsigned>(h.n_regions), static_cast<unsigned>(h.n_tests));
    }
    return true;
}

void command_full_region(const pcb::phone::Job &job)
{
    const int64_t t_start = esp_timer_get_time();
    // Custom board: any PCB. No stored template and no labels; the page sends
    // the copper levels it measured on the template photo and the region origin.
    const bool custom = job.full_board == pcb::phone::kCustomBoard;
    if (!custom && (job.full_board < 0 || job.full_board >= g_full.n)) {
        phone_note("FAILED: no full board %d in this build\n", job.full_board);
        return;
    }
    const pcb::full::Board *fbp = custom ? nullptr : &g_full.boards[job.full_board];
    const int test = custom ? 0 : job.full_test;
    const int region = job.full_region;
    char bname[8] = "custom";
    char test_name[32] = "custom";
    int x0 = job.custom_x0;
    int y0 = job.custom_y0;
    if (!custom) {
        const pcb::full::Header &h = *fbp->header;
        // test == -1: the demo page does not say which test sheet it is, so
        // the region is checked without labels (detections only).
        if (test < -1 || test >= static_cast<int>(h.n_tests) || region < 0 ||
            region >= static_cast<int>(h.n_regions)) {
            phone_note("FAILED: board %.4s has no test %d / region %d\n", h.board, test, region);
            return;
        }
        memset(bname, 0, sizeof(bname));
        memcpy(bname, h.board, 4);
        snprintf(test_name, sizeof(test_name), "%.31s", test >= 0 ? fbp->tests[test].name : "unknown");
        x0 = fbp->regions[2 * region];
        y0 = fbp->regions[2 * region + 1];
    } else if (job.custom_t_red < 0 || job.custom_t_green < 0 || region < 0) {
        phone_note("FAILED: custom board region without copper levels\n");
        return;
    }
    constexpr int W = pcb::live::kWarpSize;
    if (job.w != 2 * W || job.h != W) {
        phone_note("FAILED: expected a %dx%d region image, got %dx%d\n", 2 * W, W, job.w, job.h);
        return;
    }
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "######## full board %s, test %d (%s), region %d at (%d,%d) ########", bname,
             test + 1, test_name, region, x0, y0);

    // Template half. Stored board: levels fitted against the stored template
    // region. Custom board: the page's levels, no reference.
    int64_t t = esp_timer_get_time();
    if (!custom) {
        pcb::full::unpack_region(*fbp, region, g.board.temp);
    }
    const pcb::live::AlignResult at = pcb::live::align_rectified_color(
        job.rgb565, job.w, job.h, 0, 0, custom ? nullptr : g.board.temp,
        custom ? job.custom_t_red : -1, custom ? job.custom_t_green : -1, g_full_temp, g.warp,
        g.warp_g);
    if (!at.ok) {
        phone_note("FAILED: template region: %s\n", at.message);
        return;
    }
    int max_tshift = 0;
    int tdiff = 0;
    if (!custom) {
        max_tshift = pcb::live::refine_local(g_full_temp, g.board.temp, g.refine_scratch).max_shift;
        for (int i = 0; i < pcb::kBoardSize * pcb::kBoardSize; ++i) {
            tdiff += g_full_temp[i] != g.board.temp[i];
        }
    }
    // Test half: the template's levels, aligned to the template as photographed.
    const pcb::live::AlignResult ac = pcb::live::align_rectified_color(
        job.rgb565, job.w, job.h, W, 0, g_full_temp, at.t_red, at.t_green, g.board.test, g.warp,
        g.warp_g);
    if (!ac.ok) {
        phone_note("FAILED: test region: %s\n", ac.message);
        return;
    }
    const pcb::live::LocalRefine lr =
        pcb::live::refine_local(g.board.test, g_full_temp, g.refine_scratch);
    memcpy(g.board.temp, g_full_temp, static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize);
    // Photo noise filter: keep only solid differences (see live.hpp). The
    // warp buffers are free again and big enough for the two scratch planes.
    const int snapped = pcb::live::snap_to_template(g.board.test, g.board.temp, kSnapRadius,
                                                    g.warp, g.warp_g);
    const double align_ms = (esp_timer_get_time() - t) / 1000.0;
    const double tdiff_pct = custom ? -1.0 : 100.0 * tdiff / (pcb::kBoardSize * pcb::kBoardSize);
    ESP_LOGI(TAG, "levels red %d green %d; template vs stored %.2f%% differ (tile shift up to %d); "
                  "test shift (%d,%d), %.2f%% -> %.2f%% differ from the template; %.0f ms",
             at.t_red, at.t_green, tdiff_pct, max_tshift, ac.shift_x, ac.shift_y,
             lr.before_pct, lr.after_pct, align_ms);
    ESP_LOGI(TAG, "photo noise filter: %.2f%% of test pixels set back to the template",
             100.0 * snapped / (pcb::kBoardSize * pcb::kBoardSize));
    phone_note("OK board %s test %d region %d\n", bname, test, region);
    phone_note("A %.2f %.2f %d %d %d %d %.0f\n", tdiff_pct, lr.after_pct, at.t_red, at.t_green,
               ac.shift_x, ac.shift_y, align_ms);

    // No labels on a custom board: score against an empty meta (every firing
    // then counts as "fp"; the page shows them as detections instead).
    static pcb::BlobBoardMeta empty_meta;
    memset(&empty_meta, 0, sizeof(empty_meta));
    const pcb::BlobBoardMeta &meta = custom || test < 0 ? empty_meta : pcb::full::region_meta(*fbp, test, region);
    for (int v = 0; v < kNumVariants; ++v) {
        const Variant &var = variant(v, g.set);
        dl::Model *model = v == g_variant ? g.model : load_model(var);
        const RunConfig cfg = {var.rep, var.thresholds};
        pcb::BoardOutput out;
        static float region_logits[pcb::kTilesPerBoard][pcb::kNumClasses];
        const StageTiming tm =
            run_board(model, cfg, g.board, g.gate_scratch, var.system_gate, &out, region_logits);
        if (model != g.model) {
            delete model;
        }
        pcb::BlobBoardMeta mv = meta;
        mv.has_expect = 0;
        const pcb::Score sc = pcb::score_board(mv, out);
        char fired_hex[2 * pcb::kTilesPerBoard + 1];
        char fp_hex[2 * pcb::kTilesPerBoard + 1];
        static const char kHex[] = "0123456789abcdef";
        for (int tile = 0; tile < pcb::kTilesPerBoard; ++tile) {
            const uint8_t fired = out.fired[tile];
            const uint8_t fp = fired & static_cast<uint8_t>(~meta.y_mask[tile]) &
                               static_cast<uint8_t>(~meta.ignore_mask[tile]);
            fired_hex[2 * tile] = kHex[fired >> 4];
            fired_hex[2 * tile + 1] = kHex[fired & 15];
            fp_hex[2 * tile] = kHex[fp >> 4];
            fp_hex[2 * tile + 1] = kHex[fp & 15];
        }
        fired_hex[2 * pcb::kTilesPerBoard] = 0;
        fp_hex[2 * pcb::kTilesPerBoard] = 0;
        char found[160] = "-";
        int nf = 0;
        for (uint32_t d = 0; d < meta.n_defects && d < pcb::kMaxDefects; ++d) {
            const pcb::BlobDefect &def = meta.defects[d];
            bool hit = false;
            for (int tile = 0; tile < pcb::kTilesPerBoard; ++tile) {
                hit |= (def.tile_mask & (1u << tile)) && (out.fired[tile] & (1u << def.cls));
            }
            if (hit) {
                nf = append(found, sizeof(found), nf, "%s%u", nf ? "," : "",
                            static_cast<unsigned>(def.pad[0]));
            }
        }
        phone_note("M %s %d %d %.0f %s %s %s\n", var.key, var.system_gate ? 1 : 0, tm.tiles_run,
                   tm.total_us() / 1000.0, fired_hex, fp_hex, found);
        // First model only (the one /demo shows): how sure it is of each
        // firing, so the demo can rank them. One byte per fired (tile, class),
        // in tile then class order: (logit - threshold) x 10, clipped to 0..255.
        if (v == 0) {
            char score_hex[2 * pcb::kTilesPerBoard * pcb::kNumClasses + 1];
            int k = 0;
            for (int tile = 0; tile < pcb::kTilesPerBoard; ++tile) {
                for (int c = 0; c < pcb::kNumClasses; ++c) {
                    if (!((out.fired[tile] >> c) & 1)) {
                        continue;
                    }
                    float m = (region_logits[tile][c] - var.thresholds[c]) * 10.0f;
                    m = m < 0 ? 0 : m > 255 ? 255 : m;
                    const int b = static_cast<int>(m);
                    score_hex[k++] = kHex[b >> 4];
                    score_hex[k++] = kHex[b & 15];
                }
            }
            score_hex[k] = 0;
            phone_note("S %s %s\n", var.key, k ? score_hex : "-");
        }
        ESP_LOGI(TAG, "%-9s gate %s: ran %2d/25 tiles, found %d/%d here, FP %d, %.0f ms", var.key,
                 var.system_gate ? "on " : "off", tm.tiles_run, sc.n_found, sc.n_defects,
                 sc.false_positives, tm.total_us() / 1000.0);

        Record rec("full_region");
        rec.add_str("variant", var.key);
        rec.add_str("source", "phone");
        rec.add_str("full_board", bname);
        rec.add_int("test", test + 1);
        rec.add_str("test_name", test_name);
        rec.add_int("region", region);
        rec.add_int("x0", x0);
        rec.add_int("y0", y0);
        rec.add_int("system_gate", var.system_gate);
        rec.add_int("t_red", at.t_red);
        rec.add_int("t_green", at.t_green);
        rec.add("template_vs_stored_pct", tdiff_pct);
        rec.add_int("shift_x", ac.shift_x);
        rec.add_int("shift_y", ac.shift_y);
        rec.add("refine_before_pct", lr.before_pct);
        rec.add("refine_after_pct", lr.after_pct);
        rec.add("sharpness", ac.sharpness);
        rec.add_int("defects_here", sc.n_defects);
        rec.add_int("found_here", sc.n_found);
        rec.add_str("found_ids", found);
        rec.add_int("tp", sc.true_positives);
        rec.add_int("fp", sc.false_positives);
        rec.add_int("ignored", sc.ignored_firings);
        rec.add_int("tiles_run", tm.tiles_run);
        rec.add("align_ms", align_ms);
        rec.add("model_ms", tm.total_us() / 1000.0);
        rec.add("gate_ms", tm.gate_us / 1000.0);
        rec.add_memory();
        rec.emit();
        vTaskDelay(1);
    }
    phone_note("T %.0f\n", (esp_timer_get_time() - t_start) / 1000.0);
}
#endif

// Energy: the model runs nonstop for 30 s, then the board idles for 30 s.
// Read a USB power meter in each phase; energy per tile = (P_run - P_idle) /
// tiles per second (or P_run / tiles per second for the whole board).
void command_energy()
{
    ESP_LOGI(TAG, "energy test: 30 s of nonstop inference (gate off, stored board 0), "
                  "then 30 s idle. Read your USB power meter in each phase.");
    pcb::unpack_board(g.set, 0, g.board);
    pcb::BoardOutput out;
    int tiles = 0;
    const int64_t t0 = esp_timer_get_time();
    int64_t next_note = t0;
    while (esp_timer_get_time() - t0 < 30LL * 1000 * 1000) {
        tiles += run_board(g.model, g.cfg, g.board, g.gate_scratch, false, &out, nullptr).tiles_run;
        if (esp_timer_get_time() >= next_note) {
            ESP_LOGI(TAG, "  RUNNING -- read the meter now (%d s left)",
                     static_cast<int>(30 - (esp_timer_get_time() - t0) / 1000000));
            next_note += 10LL * 1000 * 1000;
        }
        vTaskDelay(1);
    }
    const double run_s = (esp_timer_get_time() - t0) / 1e6;
    for (int left = 30; left > 0; left -= 10) {
        ESP_LOGI(TAG, "  IDLE -- read the meter now (%d s left)", left);
        vTaskDelay(pdMS_TO_TICKS(10000));
    }
    const double tps = tiles / run_s;
    ESP_LOGI(TAG, "energy test done: %d tiles in %.1f s = %.1f tiles/s (%.2f ms per tile). "
                  "Energy per tile = power while running / %.1f", tiles, run_s, tps,
             1000.0 / tps, tps);
    Record rec("energy_run");
    rec.add_str("variant", variant(g_variant, g.set).key);
    rec.add_int("tiles", tiles);
    rec.add("run_s", run_s);
    rec.add("tiles_per_s", tps);
    rec.add("ms_per_tile", 1000.0 / tps);
    rec.add_int("cpu_mhz", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    rec.emit();
}

void command_next_variant()
{
    if (kNumVariants < 2) {
        ESP_LOGI(TAG, "this build holds one model");
        return;
    }
    g_variant = (g_variant + 1) % kNumVariants;
    delete g.model;
    const Variant &v = variant(g_variant, g.set);
    g.model = load_model(v);
    g.cfg = {v.rep, v.thresholds};
    ESP_LOGI(TAG, "model now %d/%d: %s -- %s", g_variant, kNumVariants, v.key, v.label);
}

void command_resolution()
{
    if (!g.camera_ok) {
        return;
    }
    const int next = (pcb::camera::current_size() + 1) % pcb::camera::num_sizes();
    if (pcb::camera::set_size(next)) {
        ESP_LOGI(TAG, "camera resolution now %s%s", pcb::camera::size(next).name,
                 g.flat_valid ? " (flat field cleared: record it again with w)" : "");
        g.flat_valid = false;
    }
}

bool live_setup()
{
    const size_t blob_size = static_cast<size_t>(boards_bin_end - boards_bin_start);
    if (!pcb::parse_board_blob(boards_bin_start, blob_size, &g.set)) {
        ESP_LOGE(TAG, "models/boards.bin is missing or malformed");
        return false;
    }
    apply_dataset_names(g.set);
    g.cfg = {variant(g_variant, g.set).rep, variant(g_variant, g.set).thresholds};
    if (!pcb::alloc_board(&g.board)) {
        ESP_LOGE(TAG, "board allocation failed");
        return false;
    }
    g.gate_scratch = static_cast<uint8_t *>(
        heap_caps_malloc(pcb::gate_scratch_bytes(), MALLOC_CAP_INTERNAL));
    // Color mode keeps the camera's RGB565 frame in the driver (3.8 MB at UXGA),
    // so g.frame only holds the gray copy, at most 800x600.
    g.color = is_pku(g.set);
    g.frame = static_cast<uint8_t *>(
        heap_caps_malloc(g.color ? 800 * 600 : 1600 * 1200, MALLOC_CAP_SPIRAM));
    if (g.color) {
        g.warp_g = static_cast<uint8_t *>(heap_caps_malloc(
            static_cast<size_t>(pcb::live::kWarpSize) * pcb::live::kWarpSize, MALLOC_CAP_SPIRAM));
        g.live_temp = static_cast<uint8_t *>(heap_caps_malloc(
            static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize, MALLOC_CAP_SPIRAM));
        if (!g.warp_g || !g.live_temp) {
            ESP_LOGE(TAG, "color buffer allocation failed");
            return false;
        }
    }
    g.warp = static_cast<uint8_t *>(heap_caps_malloc(
        static_cast<size_t>(pcb::live::kWarpSize) * pcb::live::kWarpSize, MALLOC_CAP_SPIRAM));
    g.refine_scratch = static_cast<uint8_t *>(heap_caps_malloc(
        static_cast<size_t>(pcb::kBoardSize) * pcb::kBoardSize, MALLOC_CAP_SPIRAM));
    g.flat_cells = static_cast<uint16_t *>(heap_caps_malloc(
        sizeof(uint16_t) * (1600 / 16) * (1200 / 16), MALLOC_CAP_SPIRAM));
    if (!g.gate_scratch || !g.frame || !g.warp || !g.flat_cells || !g.refine_scratch) {
        ESP_LOGE(TAG, "buffer allocation failed");
        return false;
    }
    g.model = load_model(variant(g_variant, g.set));
    // Long live-mode steps call this so the idle task (watchdog) can run.
    pcb::live::set_yield([]() { vTaskDelay(1); });
#if PCB_PHONE
    // Phone build: the OV3660 stays off; photos come from the phone over Wi-Fi.
    g.camera_ok = false;
    if (g.color) {
#if PCB_FULLBOARD
        full_setup();   // before start(): the page asks for the board list
#endif
        pcb::phone::start();
    }
#else
    g.camera_ok = pcb::camera::init();
    if (g.camera_ok) {
        ESP_LOGI(TAG, "camera: %s", pcb::camera::sensor_name());
    }
#endif
    Record rec("session");
    rec.add_str("camera", PCB_PHONE ? "phone" : g.camera_ok ? pcb::camera::sensor_name() : "none");
    rec.add_str("variant", variant(g_variant, g.set).key);
    rec.add_int("variants", kNumVariants);
    rec.add_int("model_flash_bytes", variant(g_variant, g.set).end - variant(g_variant, g.set).start);
    rec.add_str("input_mode", g.cfg.rep == 'C' ? "C" : g.cfg.rep == 'B' ? "B" : "A");
    rec.add_str("dataset", is_pku(g.set) ? "pku" : "deeppcb");
    rec.add_int("boards", g.set.header->n_boards);
    rec.add_int("cpu_mhz", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    rec.add_int("gate_threshold", kGateThreshold);
    rec.add_memory();
    rec.emit();
    return true;
}

void setup_serial_input()
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 256;
    cfg.tx_buffer_size = 4096;
    if (usb_serial_jtag_driver_install(&cfg) == ESP_OK) {
        usb_serial_jtag_vfs_use_driver();
    }
}

}  // namespace

extern "C" void app_main(void)
{
    setup_serial_input();
    // The XIAO's USB port drops off the bus at every reset; give the PC
    // monitor time to reconnect before printing anything important.
    for (int i = 3; i > 0; --i) {
        ESP_LOGI(TAG, "starting in %d s", i);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    if (!live_setup()) {
        ESP_LOGE(TAG, "setup failed; running the stored-image benchmark only");
        run_benchmark();
        return;
    }
    print_help();

    int64_t last_input = esp_timer_get_time();
    for (;;) {
        uint8_t ch = 0;
        const int n = usb_serial_jtag_read_bytes(&ch, 1, pdMS_TO_TICKS(200));
        if (pcb::phone::take(&g_phone_job)) {
            g_from_phone = true;
            g_phone_reply_n = 0;
            g_phone_reply[0] = 0;
            if (g_phone_job.action == 'f') {
#if PCB_FULLBOARD
                if (g_phone_job.jpeg != nullptr) {   // monitor.py saves it in live/captures/
                    printf("@@IMG phone_full%d_test%d_region%02d %d %d jpeg %u\n",
                           g_phone_job.full_board, g_phone_job.full_test + 1,
                           g_phone_job.full_region, g_phone_job.w, g_phone_job.h,
                           static_cast<unsigned>(g_phone_job.jpeg_len));
                    base64_stream(g_phone_job.jpeg, g_phone_job.jpeg_len);
                    printf("@@END %08" PRIx32 "\n", crc32(g_phone_job.jpeg, g_phone_job.jpeg_len));
                    fflush(stdout);
                }
                command_full_region(g_phone_job);
#else
                phone_note("FAILED: full-board mode needs the pku_full build\n");
#endif
            } else if (g_phone_job.board >= 0 && g_phone_job.board < static_cast<int>(g.set.header->n_boards)) {
                g.selected = g_phone_job.board;
                ESP_LOGI(TAG, "phone photo: board %d, %s", g.selected,
                         g_phone_job.action == 't' ? "TEMPLATE" : "TEST");
                if (g_phone_job.jpeg != nullptr) {   // monitor.py saves it in live/captures/
                    printf("@@IMG phone_board%d_%s %d %d jpeg %u\n", g.selected,
                           g_phone_job.action == 't' ? "template" : "test", g_phone_job.w,
                           g_phone_job.h, static_cast<unsigned>(g_phone_job.jpeg_len));
                    base64_stream(g_phone_job.jpeg, g_phone_job.jpeg_len);
                    printf("@@END %08" PRIx32 "\n", crc32(g_phone_job.jpeg, g_phone_job.jpeg_len));
                    fflush(stdout);
                }
                if (g_phone_job.action == 't') {
                    command_template();
                } else {
                    g_force_stored = g_phone_job.action == 's';
                    command_capture();
                    g_force_stored = false;
                }
            } else {
                phone_note("no board %d in this build\n", g_phone_job.board);
            }
            release_color();
            g_from_phone = false;
            if (g_phone_reply_n == 0) {
                phone_note("done (see the PC log)\n");
            }
            pcb::phone::finish(g_phone_reply);
            g_from_phone = false;
            last_input = esp_timer_get_time();
        }
        if (n <= 0) {
            // Remind every 60 s of silence, in case the monitor connected late.
            if (esp_timer_get_time() - last_input > 60LL * 1000 * 1000) {
                printf("(type h and Enter for help)\n");
                fflush(stdout);
                last_input = esp_timer_get_time();
            }
            continue;
        }
        last_input = esp_timer_get_time();
        if (ch >= '0' && ch <= '9') {
            const int index = ch - '0';
            if (index < static_cast<int>(g.set.header->n_boards)) {
                g.selected = index;
                ESP_LOGI(TAG, "selected board %d (%s, %s) -- place its %s sheet under the camera, "
                              "then type %s", index, g.set.meta[index].name,
                         g.set.meta[index].is_clean ? "clean" : "defective",
                         g.color ? "TEMPLATE" : "", g.color ? "t" : "c");
            }
            continue;
        }
        switch (ch) {
        case 'c': command_capture(); break;
        case 't': command_template(); break;
        case 'p': command_preview(); break;
        case 'v': command_view(); break;
        case 'w': command_flat_field(); break;
        case 'x':
            g.flat_valid = false;
            ESP_LOGI(TAG, "flat field cleared; using automatic light correction");
            break;
        case 'r': command_resolution(); break;
        case 'b': run_benchmark(); break;
        case 'm': command_next_variant(); break;
        case 'a':
            for (int v = 0; v < kNumVariants; ++v) {
                run_benchmark(v);
                vTaskDelay(1);
            }
            ESP_LOGI(TAG, "stored-image benchmark done for all %d model variants", kNumVariants);
            break;
        case 'e': command_energy(); break;
        case 'h': print_help(); break;
        default: break;   // Enter, spaces, unknown keys
        }
    }
}
