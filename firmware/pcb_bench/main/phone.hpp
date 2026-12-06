// A phone as the camera: the S3 runs a Wi-Fi hotspot and a small web page.
// The page (Safari on an iPhone) takes a photo, scales it to at most
// 1600x1200 and POSTs it as a JPEG (~300 KB; raw RGB565 was 3.8 MB and
// stalled over the soft-AP). The chip decodes it to RGB565, high byte first,
// as the OV3660 delivers it. Built only with PCB_PHONE=1 (OV3660 off).
//
// The upload is handed to the main loop as a Job; the main loop runs the same
// t / c pipeline as for the onboard camera and calls finish() with a short
// text that goes back to the phone.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace pcb::phone {

constexpr const char *kSsid = "PCB-S3";
constexpr const char *kPassword = "pcbdemo123";
constexpr int kMaxW = 1600;
constexpr int kMaxH = 1600;
constexpr size_t kMaxJpegBytes = 3u << 20;
constexpr int kCustomBoard = 99;   // full-board mode: any PCB, no stored template or labels

struct Job {
    uint8_t *rgb565 = nullptr;   // PSRAM, w*h*2 bytes; owned by the phone module
    int w = 0;
    int h = 0;
    int board = 0;
    char action = 'c';           // 't' = template sheet, 'c' = test sheet,
                                 // 'f' = one region of a full board (template | test side by side)
    int full_board = -1;         // action 'f': which full board, test photo and region
    int full_test = -1;
    int full_region = -1;
    int custom_t_red = -1;       // custom board (full_board == kCustomBoard): copper levels the
    int custom_t_green = -1;     // page measured on the template photo, and the region origin
    int custom_x0 = 0;
    int custom_y0 = 0;
    uint8_t *jpeg = nullptr;     // the uploaded photo (PSRAM), freed with the job
    size_t jpeg_len = 0;
};

// Full-board build: the board list the /full page reads (JSON, kept by the
// caller). Call before start(). Without it /full and /fullboard.json are 404.
void set_full_json(const char *json);

// Full-board build: the stored template of board `board` (packed rows of
// width / 8 bytes, 1 = no copper; kept by the caller), served as
// /fulltpl.bin?b=N so the page can line the photos up with it. Before start().
void set_full_template(int board, const uint8_t *packed, size_t bytes);

// Start the hotspot and the web server. Returns false if Wi-Fi failed.
bool start();

// Main loop: a waiting upload, if any (non-blocking).
bool take(Job *job);

// Main loop: the job is done; `reply` (plain text) goes back to the phone and
// the frame buffer is freed.
void finish(const char *reply);

}  // namespace pcb::phone
