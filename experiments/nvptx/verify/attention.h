#pragma once
#include "gpu.h"

struct Attention {
    CUfunction kv{}, query{}, ring{}, ahead{}, global{}, combine{};
    static constexpr uint64_t Q = 24 * 8 * 128 * 4, R = 24 * 8 * 1024 * 4, O = 24 * 8 * 8 * 128 * 4;
    static constexpr uint64_t bytes = Q + R + O + 24 * 8 * 8 * 8;
    void init(const Image &image) {
        kv = image.kernel("blood_kv");
        query = image.kernel("blood_query");
        ring = image.kernel("blood_split_ring");
        ahead = image.kernel("blood_split_ahead");
        global = image.kernel("blood_split_full");
        combine = image.kernel("blood_combine");
    }
    void run(uint64_t tmp, int record, uint64_t p, int m, int cols, int full, uint64_t qs, uint64_t rs,
             uint64_t rel, uint64_t wk, uint64_t wv, uint64_t ks, uint64_t vs, uint64_t k, uint64_t v,
             uint64_t tags, int cap, uint64_t pos, uint64_t out) {
        uint64_t q = tmp, bias = q + Q, parts = bias + R, ms = parts + O;
        launch(kv, 8, 128 * m, 32 * m, p, m, cols, full, wk, wv, ks, vs, k, v, tags, cap, pos, record);
        grid(query, 24, m, 256, 80, p, cols, full, qs, rs, rel, pos, q, bias);
        grid(full ? (m < 8 ? ahead : global) : ring, 8 * m, 24, 128, 2080, q, bias, k, v, tags, cap, full, pos, parts, ms);
        grid(combine, 24, m, 128, 0, p, cols, parts, ms, out);
    }
};
