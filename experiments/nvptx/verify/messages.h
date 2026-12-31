#pragma once
#include "gpu.h"

struct Messages {
    CUfunction embed{}, join{}, down{}, apply{}, norm{};
    void init(const Image &image) {
        embed = image.kernel("blood_embed");
        join = image.kernel("blood_join");
        down = image.kernel("blood_gate_down");
        apply = image.kernel("blood_gate_apply");
        norm = image.kernel("blood_gate_norm");
    }
    void run(uint64_t cat, uint64_t low, uint64_t gated, uint64_t h, int shared, uint64_t msg, int groups,
             int m, uint64_t w, uint64_t f, uint64_t a, uint64_t nw, uint64_t y, uint64_t z) const {
        grid(join, m, groups, 256, 64, h, shared, msg, m, cat);
        grid(down, 16 * m, groups, 128, 0, cat, w, m, low);
        grid(apply, 288, groups, 256, 0, h, shared, msg, low, m, f, a, gated);
        grid(norm, m, groups, 256, 32, gated, m, nw, y, z);
    }
};
