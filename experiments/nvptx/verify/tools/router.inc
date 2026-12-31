// Exercise all decode sizes and exact tie order, including exceptional scores.
static void router_test() {
    Buffer<uint16_t> x(8 * 2304), w(128 * 2304);
    Buffer<float> bias(128), sig(128 * 8), score(128 * 8), wt(8 * 8);
    Buffer<int32_t> ids(8 * 8);
    Image nvcc;
    nvcc.load("tiled.cubin");
    auto nd = nvcc.kernel("cuda_route_dot"), np = nvcc.kernel("cuda_route_pick");
    auto dot = blood.kernel("blood_route_dot"), pick = blood.kernel("blood_route_pick");
    vector<uint16_t> xx(x.n), ww(w.n);
    vector<float> bb(bias.n);
    for (int pattern = 0; pattern < 16; pattern++) {
        auto fillbits = [&](vector<uint16_t> &v) {
            for (auto &a : v) {
                a = uint16_t((rng() & 0x8000) | (0x3c00 + (rng() % 768)));
                if (pattern == 1)
                    a = 0;
                if (pattern == 2)
                    a = uint16_t(rng() & 0x807f);
                if (pattern == 3)
                    a = uint16_t(rng());
                if (pattern == 4)
                    a = uint16_t((rng() & 0x8000) | 0x7f7f);
                if (pattern > 6)
                    a = uint16_t((rng() & 0x8000) | (0x3900 + pattern * 30 + rng() % 1152));
            }
        };
        fillbits(xx);
        fillbits(ww);
        for (size_t i = 0; i < bb.size(); i++) {
            bb[i] = (int(rng() % 4096) - 2048) / 16384.0f;
            if (pattern <= 2 && pattern > 0)
                bb[i] = 0;
            if (pattern == 5)
                bb[i] = i % 5 == 0 ? NAN : (i % 3 ? INFINITY : -INFINITY);
            if (pattern == 6)
                bb[i] = i % 2 ? -1e38f : -INFINITY;
        }
        x.write(xx);
        w.write(ww);
        bias.write(bb);
        for (int m = 1; m <= 8; m++) {
            vector<Case> cases = {
                {"cuda",
                 [&]() { check(bl_router(x.addr(), m, w.addr(), bias.addr(), ids.addr(), wt.addr())); }},
                {"cuda_rank",
                 [&]() {
                     launch(nd, 32 * m, 128, 0, x.addr(), w.addr(), bias.addr(), sig.addr(), score.addr());
                     launch(np, m, 128, 80, sig.addr(), score.addr(), ids.addr(), wt.addr());
                 }},
                {"blood", [&]() {
                     launch(dot, 32 * m, 128, 0, x.addr(), w.addr(), bias.addr(), sig.addr(), score.addr());
                     launch(pick, m, 128, 80, sig.addr(), score.addr(), ids.addr(), wt.addr());
                 }}};
            vector<int32_t> ref;
            vector<float> ref_wt;
            for (auto &c : cases) {
                bool base = c.name == "cuda";
                ids.poison(m * 8, base);
                wt.poison(m * 8, base);
                sig.poison(m * 128, base);
                score.poison(m * 128, base);
                c.run();
                check(bl_sync());
                sig.intact(m * 128);
                score.intact(m * 128);
                auto got = ids.checked(m * 8);
                auto vals = wt.checked(m * 8);
                if (base) {
                    ref = got;
                    ref_wt = vals;
                } else {
                    if (memcmp(ref_wt.data(), vals.data(), m * 8 * sizeof(float)) || ref != got)
                        fprintf(stderr, "router pattern=%d rows=%d\n", pattern, m);
                    verify("router ids", ref, got);
                    verify("router weights", ref_wt, vals);
                }
            }
            if (!pattern && rounds)
                bench("router", m, 128, cases, 20, 32);
        }
    }
}
