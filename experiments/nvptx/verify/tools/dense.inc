#include "dense.h"

static void dense_test() {
    Dense d;
    d.init(blood);
    constexpr int h = 2304, nmax = 8664;
    Buffer<uint16_t> x(1024 * 9216), y(1024 * h);
    Buffer<float> z(1024 * h), sc(nmax), sb(nmax), filter(h * 4), state(h * 14);
    Buffer<uint8_t> w(9216 * h), b(6912 * h);
    Buffer<uint32_t> segments(24);
    vector<uint16_t> in(x.n);
    for (auto &a : in)
        a = uint16_t((rng() & 0x8000) | (0x3c00 + rng() % 1024));
    x.write(in);
    for (auto buf : {&w, &b}) {
        vector<uint8_t> wt(buf->n);
        for (auto &q : wt) {
            q = uint8_t(rng());
            if ((q & 127) == 127)
                q = 0;
        }
        buf->write(wt);
    }
    vector<float> initial(state.n);
    for (auto &a : initial)
        a = float(int(rng() % 2048) - 1024) / 1024;
    for (auto buf : {&filter, &sc, &sb}) {
        vector<float> p(buf->n);
        for (auto &a : p)
            a = float(int(rng() % 2048) - 1024) / (buf == &filter ? 1024 : 65536);
        buf->write(p);
    }
    auto compare = [&](vector<Case> cases, int m, int n, bool bf, bool fp, bool history) {
        vector<uint16_t> output16;
        vector<float> output32, s;
        for (auto &c : cases) {
            bool base = c.name == "cuda";
            if (history)
                state.write(initial);
            if (bf)
                y.poison(m * n, base);
            if (fp)
                z.poison(m * n, base);
            c.run();
            check(bl_sync());
            if (bf) {
                auto got = y.checked(m * n);
                if (base)
                    output16 = got;
                else
                    verify("dense BF16", output16, got);
            }
            if (fp) {
                auto got = z.checked(m * n);
                if (base)
                    output32 = got;
                else
                    verify("dense FP32", output32, got);
            }
            if (history) {
                auto got = state.checked(state.n);
                if (base)
                    s = got;
                else
                    verify("dense state", s, got);
            }
        }
    };
    for (int m = 1; m <= 8; m++) {
        for (int shared = 0; shared <= 1; shared++)
            for (int ns : {6, 8}) {
                vector<uint32_t> seg;
                int n = 0;
                const int widths[] = {3072, 3072, 384, 24, 1024, 1024, 32, 32};
                const int sources[] = {0, 0, 0, 0, 1, 2, 1, 2};
                for (int i = 0; i < ns; i++) {
                    seg.push_back(n);
                    n += widths[i];
                    seg.push_back(n);
                    seg.push_back(shared ? 0 : sources[i]);
                }
                segments.write(seg);
                vector<Case> cases = {
                    {"cuda",
                     [&]() {
                         check(bl_proj(x.addr(), m, w.addr(), sc.addr(), n, segments.addr(), ns, z.addr()));
                     }},
                    {"nvvm", [&]() {
                         d.project(x.addr(), m, w.addr(), sc.addr(), n, segments.addr(), ns, z.addr());
                     }}};
                compare(cases, m, n, false, true, false);
                if (rounds && !shared && (m == 1 || m == 4 || m == 8))
                    bench("proj", m, n, cases, 16, 16);
            }
        for (int rec = 0; rec <= 1; rec++) {
            check(bl_set_spec_record(rec));
            vector<Case> cases = {{"cuda",
                                   [&]() {
                                       check(bl_proj_conv(x.addr(), m, w.addr(), sc.addr(), filter.addr(),
                                                          state.addr(), z.addr()));
                                   }},
                                  {"nvvm", [&]() {
                                       d.project_conv(x.addr(), m, w.addr(), sc.addr(), filter.addr(),
                                                      state.addr(), z.addr());
                                   }}};
            compare(cases, m, h, false, true, true);
            if (rec && rounds && (m == 1 || m == 4 || m == 8))
                bench("conv", m, h, cases, 16, 16);
        }
    }
    check(bl_set_spec_record(0));
    struct Shape {
        int k, n;
    };
    for (auto [k, n] : vector<Shape>{{128, 17},
                                     {256, 511},
                                     {2304, 576},
                                     {2304, 2048},
                                     {2304, 6144},
                                     {4096, 2304},
                                     {6912, 2304},
                                     {9216, 2304}}) {
        for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 257, 1024}) {
            if (m > 8 && !((k == 9216 && n == 2304) || (k == 2304 && n == 2048)))
                continue;
            vector<Case> cases = {
                {"cuda",
                 [&]() { check(bl_df_linear(x.addr(), m, k, w.addr(), sc.addr(), n, y.addr(), z.addr())); }},
                {"nvvm", [&]() { d.draft(x.addr(), m, k, w.addr(), sc.addr(), n, y.addr(), z.addr()); }}};
            compare(cases, m, n, true, true, false);
            if ((m == 8 && n == 6144) || (m == 1024 && k == 9216)) {
                cases = {
                    {"cuda",
                     [&]() { check(bl_df_linear(x.addr(), m, k, w.addr(), sc.addr(), n, y.addr(), 0)); }},
                    {"nvvm", [&]() { d.draft(x.addr(), m, k, w.addr(), sc.addr(), n, y.addr(), 0); }}};
                compare(cases, m, n, true, false, false);
                if (rounds)
                    bench("draft", m, k, cases, m == 8 ? 12 : 2, m == 8 ? 16 : 1);
            }
        }
    }
    for (int m = 1; m <= 8; m++)
        for (int n : {1, 15, 17, 256, 6912}) {
            vector<Case> cases = {
                {"cuda",
                 [&]() {
                     check(bl_df_swiglu_linear(x.addr(), m, h, w.addr(), sc.addr(), b.addr(), sb.addr(), n,
                                               y.addr()));
                 }},
                {"nvvm",
                 [&]() { d.swiglu(x.addr(), m, h, w.addr(), sc.addr(), b.addr(), sb.addr(), n, y.addr()); }}};
            compare(cases, m, n, true, false, false);
            if (rounds && n == 6912 && m == 8)
                bench("swiglu", m, n, cases, 10, 10);
        }
}
