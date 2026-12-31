#pragma once
#include "gpu.h"

struct PromptAttention {
    CUfunction kv{}, state{}, query{}, attn{};
    static constexpr uint64_t Q = 24 * 1024 * 128 * 2, R = 24 * 1024 * 16 * 4, bytes = Q + R;
    void init(const Image &image) {
        kv = image.kernel("blood_prompt_kv");
        state = image.kernel("blood_prompt_kv_state");
        query = image.kernel("blood_prompt_query");
        attn = image.kernel("blood_prompt_attention");
    }
    void run(uint64_t tmp, uint64_t cursor, uint64_t p, int m, int cols, int full, uint64_t qs, uint64_t rs,
             uint64_t rel, uint64_t wk, uint64_t wv, uint64_t ks, uint64_t vs, uint64_t k, uint64_t v,
             uint64_t tags, int cap, uint64_t pos, uint64_t out) {
        uint64_t bias = tmp + Q;
        grid(kv, 8, m, 128, 32, p, m, cols, full, wk, wv, ks, vs, k, v, tags, cap, pos);
        launch(state, 8, 128, 0, p, m, cols, ks, vs, cursor);
        grid(query, 24, m, 160, 16, p, cols, full, qs, rs, pos, tmp, bias);
        grid(attn, 24, (m + 63) / 64, 128, 42240, p, m, cols, full, tmp, bias, rel, k, v, cap, pos, out);
    }
};
