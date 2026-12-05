#include "fullboard.hpp"

#include <string.h>

namespace pcb::full {

bool parse(const uint8_t *blob, size_t size, Set *out)
{
    *out = Set{};
    size_t at = 0;
    while (at + sizeof(Header) <= size && out->n < kMaxBoards) {
        const auto *h = reinterpret_cast<const Header *>(blob + at);
        if (memcmp(h->magic, "PCBF", 4) != 0) {
            break;   // the embedding may add a trailing zero byte
        }
        if (h->version != 1 || h->n_regions == 0 || h->n_regions > kMaxRegions ||
            h->n_tests == 0 || h->width % 8 != 0 || h->block_bytes > size - at) {
            return false;
        }
        const size_t need = sizeof(Header) + 4 * kMaxRegions + 512 * h->n_tests
                            + sizeof(BlobBoardMeta) * h->n_tests * h->n_regions
                            + static_cast<size_t>(h->width) / 8 * h->height;
        if (need > h->block_bytes) {
            return false;
        }
        Board &b = out->boards[out->n++];
        const uint8_t *p = blob + at + sizeof(Header);
        b.header = h;
        b.regions = reinterpret_cast<const uint16_t *>(p);
        p += 4 * kMaxRegions;
        b.tests = reinterpret_cast<const Test *>(p);
        p += 512 * h->n_tests;
        b.meta = reinterpret_cast<const BlobBoardMeta *>(p);
        p += sizeof(BlobBoardMeta) * h->n_tests * h->n_regions;
        b.packed = p;
        at += h->block_bytes;
    }
    return out->n > 0;
}

void unpack_region(const Board &b, int region, uint8_t *out)
{
    const int x0 = b.regions[2 * region];
    const int y0 = b.regions[2 * region + 1];
    const size_t row_bytes = b.header->width / 8;
    for (int y = 0; y < kBoardSize; ++y) {
        const uint8_t *row = b.packed + static_cast<size_t>(y0 + y) * row_bytes;
        uint8_t *dst = out + static_cast<size_t>(y) * kBoardSize;
        for (int x = 0; x < kBoardSize; ++x) {
            const int bx = x0 + x;
            dst[x] = (row[bx >> 3] >> (7 - (bx & 7))) & 1u;
        }
    }
}

}  // namespace pcb::full
