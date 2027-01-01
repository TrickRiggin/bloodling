#pragma once
#include "gpu.h"

// One scratch arena can be shared across sequential launches.
struct Prompt {
    CUfunction groups{}, up[4]{}, reduce[4]{}, sum{};
    CUfunction proj{}, output{}, proj64{}, output64{}, conv{}, state{};
    CUfunction join{}, down{}, apply{}, norm{}, route{}, pick{};
    static constexpr uint64_t cat_bytes = 3 * 1024 * 4608 * 2;
    static constexpr uint64_t low_bytes = 3 * 1024 * 64 * 4;
    static constexpr uint64_t gate_bytes = cat_bytes + low_bytes + 3 * 1024 * 2304 * 4;
    void init(const Image &image) {
        groups = image.kernel("blood_prompt_groups");
        up[0] = image.kernel("blood_prompt_up4");
        up[1] = image.kernel("blood_prompt_up8");
        reduce[0] = image.kernel("blood_prompt_down4");
        reduce[1] = image.kernel("blood_prompt_down8");
        up[2] = image.kernel("blood_prompt_up4_short");
        up[3] = image.kernel("blood_prompt_up8_short");
        reduce[2] = image.kernel("blood_prompt_down4_short");
        reduce[3] = image.kernel("blood_prompt_down8_short");
        sum = image.kernel("blood_prompt_sum");
        proj64 = image.kernel("blood_prompt_proj64");
        output64 = image.kernel("blood_prompt_out64");
        proj = image.kernel("blood_prompt_proj");
        output = image.kernel("blood_prompt_out");
        conv = image.kernel("blood_prompt_conv");
        state = image.kernel("blood_prompt_state");
        join = image.kernel("blood_join_prompt");
        down = image.kernel("blood_prompt_down");
        apply = image.kernel("blood_prompt_apply");
        norm = image.kernel("blood_gate_norm");
        route = image.kernel("blood_prompt_route");
        pick = image.kernel("blood_route_pick");
    }
    void project(uint64_t x, int m, uint64_t w, uint64_t sc, int n, uint64_t seg, int ns, uint64_t y) {
        if (m >= 512)
            grid(proj64, (n + 63) / 64, (m + 63) / 64, 256, 18432, x, m, w, sc, n, seg, ns, y);
        else
            grid(proj, (n + 63) / 64, (m + 31) / 32, 256, 13824, x, m, w, sc, n, seg, ns, y);
    }
    void convolve(uint64_t tmp, int m, uint64_t cw, uint64_t s, uint64_t y, uint64_t cursor) {
        grid(conv, 9, m, 256, 0, tmp, cw, s, y);
        launch(state, 9, 256, 0, tmp, m, s, cursor);
    }
    void project_conv(uint64_t tmp, uint64_t x, int m, uint64_t w, uint64_t sc, uint64_t cw, uint64_t s,
                      uint64_t y, uint64_t cursor) {
        if (m >= 512)
            grid(output64, 36, (m + 63) / 64, 256, 18432, x, m, w, sc, tmp);
        else
            grid(output, 36, (m + 31) / 32, 256, 13824, x, m, w, sc, tmp);
        convolve(tmp, m, cw, s, y, cursor);
    }
    void experts(uint64_t slots, uint64_t tmp, uint64_t red, uint64_t x, int m, uint64_t idx, uint64_t wt,
                 uint64_t wa, uint64_t sa, uint64_t fa, uint64_t wb, uint64_t sb, uint64_t fb, int fmt,
                 uint64_t cw, uint64_t s, uint64_t act, uint64_t y, uint64_t cursor) {
        int buckets = 128 + m * 8 / (m <= 256 ? 32 : 64);
        launch(groups, 1, 256, 528, idx, m, slots);
        constexpr int shared = 26368; // Either route can use the 32-row tile.
        if (m <= 256)
            fmt += 2;
        grid(up[fmt], 36, buckets, 256, shared, x, slots, wa, sa, fa, act);
        grid(reduce[fmt], 36, buckets, 256, shared, act, slots, wb, sb, fb, tmp);
        grid(sum, 9, m, 256, 0, tmp, wt, red);
        convolve(red, m, cw, s, y, cursor);
    }
    void gates(uint64_t tmp, uint64_t h, int shared, uint64_t msg, int count, int m, uint64_t w, uint64_t f,
               uint64_t a, uint64_t nw, uint64_t bf, uint64_t out) {
        uint64_t cat = tmp, low = cat + cat_bytes, z = low + low_bytes;
        grid(join, m, count, 256, 64, h, shared, msg, m, cat);
        grid(down, 4 * count, (m + 31) / 32, 128, 26112, cat, w, m, low);
        grid(apply, 72 * count, (m + 63) / 64, 256, 34816, h, shared, msg, low, m, f, a, z);
        grid(norm, m, count, 256, 32, z, m, nw, bf, out);
    }
    void router(uint64_t tmp, uint64_t x, int m, uint64_t w, uint64_t bias, uint64_t ids, uint64_t weights) {
        auto y = tmp + 1024 * 128 * 4;
        grid(route, 8, (m + 31) / 32, 128, 26112, x, w, m, bias, tmp, y);
        launch(pick, m, 128, 80, tmp, y, ids, weights);
    }
};
