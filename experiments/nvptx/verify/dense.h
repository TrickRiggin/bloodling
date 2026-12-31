#pragma once
#include "experts.h"

struct Dense {
    CUfunction proj{}, conv{}, linear{}, gate{};
    void init(const Image &lab) {
        proj = lab.kernel("blood_proj");
        conv = lab.kernel("blood_proj_conv");
        linear = lab.kernel("blood_df_linear");
        gate = lab.kernel("blood_df_swiglu");
    }
    void project(uint64_t x, int m, uint64_t w, uint64_t sc, int n, uint64_t seg, int ns, uint64_t y) const {
        launch(proj, (n + 15) / 16, 192, 3072, x, m, w, sc, n, seg, ns, y);
    }
    void project_conv(uint64_t x, int m, uint64_t w, uint64_t sc, uint64_t cw, uint64_t state,
                      uint64_t y) const {
        launch(conv, 144, 256, 4096, x, m, w, sc, cw, state, bl::g_spec_record, y);
    }
    void draft(uint64_t x, int m, int k, uint64_t w, uint64_t sc, int n, uint64_t y, uint64_t z) const {
        grid(linear, (n + 15) / 16, (m + 7) / 8, 256, 4096, x, m, k, w, sc, n, y, z);
    }
    void swiglu(uint64_t x, int m, int k, uint64_t w, uint64_t sc, uint64_t v, uint64_t sv, int n,
                uint64_t y) const {
        launch(gate, (n + 15) / 16, 192, 6144, x, m, k, w, sc, v, sv, n, y);
    }
};
