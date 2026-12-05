// Full-board mode (PCB_DATASET=pku_full): whole PKU boards embedded in flash
// (tools/make_fullboard.py writes fullboard.bin; FULL_BOARD.md explains it).
//
// Each board is padded and split into 640x640 regions whose origins are
// multiples of 120, so all regions share one global 160/120 tile grid. The
// phone page rectifies a photo of the whole printed board and sends one
// region at a time; the chip checks it against the stored template region and
// scores it with the region's labels (the same BlobBoardMeta as boards.bin).
//
// The layout here must match make_fullboard.py byte for byte.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "boards.hpp"

namespace pcb::full {

constexpr int kMaxRegions = 64;
constexpr int kMaxBoxes = 39;
constexpr int kMaxBoards = 4;

#pragma pack(push, 1)
struct Header {
    char magic[4];          // "PCBF"
    uint32_t version;       // 1
    uint32_t width;         // padded board, board pixels (22.4 px/mm)
    uint32_t height;
    uint32_t n_regions;
    uint32_t n_tests;
    uint32_t photo_w;       // the board photo inside the padding
    uint32_t photo_h;
    float fid_size;         // corner squares of the print, board pixels
    float fid_offset;
    float mark_size;        // small square right of the top-left corner square
    float mark_dx;
    char board[4];          // "06"
    uint32_t block_bytes;   // this board's whole block, header included
    uint8_t pad[8];
};
struct Box {
    uint16_t x1, y1, x2, y2;
    uint8_t cls;            // class channel 0..5
    uint8_t pad[3];
};
struct Test {
    char name[32];
    uint32_t n_boxes;
    Box boxes[kMaxBoxes];
    uint8_t pad[512 - 36 - 12 * kMaxBoxes];
};
#pragma pack(pop)

static_assert(sizeof(Header) == 64, "header layout must match make_fullboard.py");
static_assert(sizeof(Box) == 12, "box layout must match make_fullboard.py");
static_assert(sizeof(Test) == 512, "test layout must match make_fullboard.py");

struct Board {
    const Header *header = nullptr;
    const uint16_t *regions = nullptr;   // n_regions x (x0, y0)
    const Test *tests = nullptr;
    const BlobBoardMeta *meta = nullptr; // n_tests x n_regions
    const uint8_t *packed = nullptr;     // height rows of width / 8 bytes
};

struct Set {
    int n = 0;
    Board boards[kMaxBoards];
};

// Index a fullboard.bin. Returns false if it is malformed.
bool parse(const uint8_t *blob, size_t size, Set *out);

// The stored 0/1 template of region `region` (640x640 bytes).
void unpack_region(const Board &b, int region, uint8_t *out);

inline const BlobBoardMeta &region_meta(const Board &b, int test, int region)
{
    return b.meta[static_cast<size_t>(test) * b.header->n_regions + region];
}

}  // namespace pcb::full
