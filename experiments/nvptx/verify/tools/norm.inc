static void normal(Buffer<float> &b, float scale = 1.f) {
    vector<float> values(b.n);
    for (auto &x : values)
        x = float(int(rng() % 4096) - 2048) / 2048 * scale;
    b.write(values);
}
static void bfloat(Buffer<uint16_t> &b) {
    vector<uint16_t> values(b.n);
    for (auto &x : values)
        x = uint16_t((rng() & 0x8000) | (0x3b00 + rng() % 1200));
    b.write(values);
}
#include "messages.h"
static void norm_test() {
    constexpr int H = 2304, N = 8 * 3 * H;
    Messages lab;
    lab.init(blood);
    Buffer<float> h(N), msg(N), w(3 * H), f(3 * H * 64), g(3 * H * 64), cat(2 * N), low(3 * 8 * 64), tmp(N),
        out(N);
    Buffer<uint16_t> bf(N), table(201 * H), wd(3 * 4608 * 64);
    Buffer<uint64_t> ids(8);
    ids.write({200, 33, 128, 0, 48, 129, 101, 32});
    normal(h);
    normal(msg);
    normal(w);
    bfloat(table);
    bfloat(wd);
    for (int m = 1; m <= 8; m++) {
        out.poison(m * H, true);
        check(bl_embed_norm(ids.addr(), m, table.addr(), w.addr(), out.addr()));
        check(bl_sync());
        auto ref = out.checked(m * H);
        out.poison(m * H, false);
        launch(lab.embed, m, 256, 32, ids.addr(), table.addr(), w.addr(), out.addr());
        check(bl_sync());
        verify("embedding", ref, out.checked(m * H));
    }
    for (int pattern = 0; pattern < 3; pattern++) {
        normal(f, pattern == 0 ? 0.006f : pattern == 1 ? 1.f : 0);
        normal(g, pattern == 0 ? 0.007f : pattern == 1 ? 2.f : 0);
        for (int m = 1; m <= 8; m++)
            for (int count = 1; count <= 3; count++)
                for (int shared : {0, 1}) {
                    int n = H * m * count;
                    vector<Case> cases = {
                        {"cuda",
                         [&]() {
                             check(bl_message_gates(h.addr(), shared, msg.addr(), count, m, wd.addr(),
                                                    f.addr(), g.addr(), w.addr(), bf.addr(), out.addr()));
                         }},
                        {"nvvm", [&]() {
                             lab.run(cat.addr(), low.addr(), tmp.addr(), h.addr(), shared, msg.addr(), count,
                                     m, wd.addr(), f.addr(), g.addr(), w.addr(), bf.addr(), out.addr());
                         }}};
                    vector<float> ref;
                    vector<uint16_t> half;
                    for (auto &c : cases) {
                        bool base = c.name == "cuda";
                        bf.poison(n, base);
                        out.poison(n, base);
                        cat.poison(n * 2, base);
                        low.poison(count * m * 64, base);
                        tmp.poison(n, base);
                        c.run();
                        check(bl_sync());
                        cat.intact(n * 2);
                        low.intact(count * m * 64);
                        tmp.intact(n);
                        auto y = bf.checked(n);
                        auto z = out.checked(n);
                        if (base) {
                            ref = z;
                            half = y;
                        } else {
                            if (ref != z || half != y)
                                fprintf(stderr, "gate p=%d m=%d g=%d share=%d\n", pattern, m, count, shared);
                            verify("message FP32", ref, z);
                            verify("message BF16", half, y);
                        }
                    }
                    if (rounds && !pattern && !shared && (count == 1 || count == 3) &&
                        (m == 1 || m == 4 || m == 8))
                        bench("gates", m, count, cases, 16, 8);
                }
    }
}
