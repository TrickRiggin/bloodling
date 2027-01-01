#pragma once
#include "gpu.h"

namespace bl {
extern int32_t g_spec_record;
}

// CUDA graphs retain the arguments. Allocate grouping and down temporaries
// once, before capture, on the same serial stream as the host engine.
struct Experts {
    CUfunction group{}, up[4]{}, down[4]{}, reduce{};
    void init(const Image &lab) {
        group = lab.kernel("blood_groups");
        up[0] = lab.kernel("blood_up4");
        up[1] = lab.kernel("blood_up8");
        down[0] = lab.kernel("blood_down4");
        down[1] = lab.kernel("blood_down8");
        up[2] = lab.kernel("blood_up4_single");
        up[3] = lab.kernel("blood_up8_single");
        down[2] = lab.kernel("blood_down4_single");
        down[3] = lab.kernel("blood_down8_single");
        reduce = lab.kernel("blood_sum_conv");
    }
    void run(uint64_t slots, uint64_t tmp, uint64_t x, int m, uint64_t idx, uint64_t wts, uint64_t wa,
             uint64_t sa, uint64_t fa, uint64_t wb, uint64_t sb, uint64_t fb, int fmt, uint64_t conv,
             uint64_t state, uint64_t act, uint64_t out) const {
        if (m == 1)
            fmt += 2;
        else
            launch(group, m, 256, 0, idx, m, slots);
        grid(up[fmt], m * 8, 144, 576, 18 * 512, x, idx, slots, wa, sa, fa, act);
        grid(down[fmt], m * 8, 144, 288, 9 * 512, act, idx, slots, wb, sb, fb, tmp);
        launch(reduce, 72, 32 * m, 128 * (m + 3), tmp, m, wts, conv, state, bl::g_spec_record, out);
    }
};
