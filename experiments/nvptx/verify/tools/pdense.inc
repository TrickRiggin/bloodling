#include "prompt.h"

static void pdense_test() {
    Prompt d;
    d.init(blood);
    constexpr int h = 2304, nmax = 8664;
    Buffer<uint16_t> x(1024 * 9216), y(1024 * h);
    Buffer<float> z(1024 * nmax), tmp(1024 * h), sc(nmax), sb(nmax), filter(h * 4), state(h * 14);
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
    for (int m : {9, 13, 17, 31, 32, 33, 63, 64, 65, 127, 255, 512, 1023, 1024}) {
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
                if (rounds && !shared && (m == 64 || m == 512 || m == 1024))
                    bench("proj", m, n, cases, 4, 4);
            }
        for (int rec : {0}) {
            check(bl_set_spec_record(rec));
            vector<Case> cases = {{"cuda",
                                   [&]() {
                                       check(bl_proj_conv(x.addr(), m, w.addr(), sc.addr(), filter.addr(),
                                                          state.addr(), z.addr()));
                                   }},
                                  {"nvvm", [&]() {
                                       d.project_conv(tmp.addr(), x.addr(), m, w.addr(), sc.addr(),
                                                      filter.addr(), state.addr(), z.addr(), uint64_t(0));
                                   }}};
            compare(cases, m, h, false, true, true);
            if (rounds && (m == 64 || m == 512 || m == 1024))
                bench("conv", m, h, cases, 4, 4);
        }
    }
}
