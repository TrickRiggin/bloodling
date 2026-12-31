#include "prompt.h"
static void pgate_test() {
    constexpr int H = 2304, N = 3 * 1024 * H;
    Prompt candidate;
    candidate.init(blood);
    Buffer<uint8_t> scratch(Prompt::gate_bytes);
    Buffer<float> h(N), msg(N), w(3 * H), f(3 * H * 64), g(3 * H * 64), out(N), bias(128), weights(8192);
    Buffer<uint16_t> bf(N), wd(3 * 4608 * 64), rx(1024 * H), rw(128 * H);
    Buffer<uint32_t> idx(8192);
    normal(h);
    normal(msg);
    normal(w);
    bfloat(wd);
    normal(f, .044f);
    normal(g, .022f);
    bfloat(rx);
    bfloat(rw);
    normal(bias);
    for (int m : {9, 13, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 123, 255, 512, 1023, 1024}) {
        vector<Case> route = {
            {"cuda",
             [&]() { check(bl_router(rx.addr(), m, rw.addr(), bias.addr(), idx.addr(), weights.addr())); }},
            {"nvvm", [&]() {
                 candidate.router(scratch.addr(), rx.addr(), m, rw.addr(), bias.addr(), idx.addr(),
                                  weights.addr());
             }}};
        vector<float> ref_w;
        vector<uint32_t> ref_i;
        for (auto &c : route) {
            bool ref = c.name == "cuda";
            idx.poison(m * 8, ref);
            weights.poison(m * 8, ref);
            c.run();
            check(bl_sync());
            scratch.intact(scratch.n);
            auto i = idx.checked(m * 8);
            auto v = weights.checked(m * 8);
            if (ref) {
                ref_i = i;
                ref_w = v;
            } else {
                verify("prompt-ids", ref_i, i);
                verify("prompt-weights", ref_w, v);
            }
        }
        if (rounds && (m == 64 || m == 512 || m == 1024))
            bench("route", m, 128, route, 8, 4);
        for (int count : {1, 3})
            for (int shared : {0, 1}) {
                const int n = m * count * H;
                uint64_t z = shared ? out.addr() : 0;
                vector<Case> cases = {
                    {"cuda",
                     [&]() {
                         check(bl_message_gates(h.addr(), shared, msg.addr(), count, m, wd.addr(), f.addr(),
                                                g.addr(), w.addr(), bf.addr(), z));
                     }},
                    {"nvvm", [&]() {
                         candidate.gates(scratch.addr(), h.addr(), shared, msg.addr(), count, m, wd.addr(),
                                         f.addr(), g.addr(), w.addr(), bf.addr(), z);
                     }}};
                vector<float> ref;
                vector<uint16_t> half;
                for (auto &c : cases) {
                    bool is_ref = c.name == "cuda";
                    out.poison(n, is_ref);
                    bf.poison(n, is_ref);
                    c.run();
                    check(bl_sync());
                    scratch.intact(scratch.n);
                    auto y = bf.checked(n);
                    auto zz = out.checked(n);
                    if (is_ref) {
                        ref = zz;
                        half = y;
                    } else {
                        if (half != y || (z && ref != zz))
                            fprintf(stderr, "gate m=%d count=%d shared=%d\n", m, count, shared);
                        if (z)
                            verify("prompt-fp32", ref, zz);
                        verify("prompt-bf16", half, y);
                    }
                }
                if (rounds && !shared && (m == 64 || m == 512 || m == 1024))
                    bench("gates", m, count, cases, 4, 4);
            }
    }
}
