// A phone as the camera: the S3 runs a Wi-Fi hotspot and a small web page.
// The page (Safari on an iPhone) takes a photo, scales it to at most
// 1600x1200, converts it to RGB565 (high byte first, as the OV3660 delivers
// it) and POSTs the raw pixels. No JPEG decoding on the chip.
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

struct Job {
    uint8_t *rgb565 = nullptr;   // PSRAM, w*h*2 bytes; owned by the phone module
    int w = 0;
    int h = 0;
    int board = 0;
    char action = 'c';           // 't' = template sheet, 'c' = test sheet
};

// Start the hotspot and the web server. Returns false if Wi-Fi failed.
bool start();

// Main loop: a waiting upload, if any (non-blocking).
bool take(Job *job);

// Main loop: the job is done; `reply` (plain text) goes back to the phone and
// the frame buffer is freed.
void finish(const char *reply);

}  // namespace pcb::phone
