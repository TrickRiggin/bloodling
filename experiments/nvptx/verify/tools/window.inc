// 32 query heads, 8 KV heads, four floats per lane. A 2048-row cache.
static void window_test() {
    int hq = 4096, hkv = 1024;
    Buffer<uint16_t> q(8 * hq), k(8 * hkv), v(8 * hkv), past_k(2048 * hkv), past_v(2048 * hkv),
        out(8 * hq + 32);
    Buffer<int64_t> pos(1);
    auto fn = blood.kernel("blood_window");
    Image alt;
    alt.load("tiled.cubin");
    auto nf = alt.kernel("cuda_window");
    auto init = [](Buffer<uint16_t> &b, int p) {
        vector<uint16_t> d(b.n);
        for (size_t i = 0; i < b.n; i++) {
            switch (p) {
            case 0:
                d[i] = uint16_t((rng() & 0x8000) | (0x3b00 + rng() % 1280));
                break;
            case 1:
                d[i] = i % 4 < 2 ? 0 : 0x8000;
                break;
            case 2:
                d[i] = uint16_t(rng() & 0x807f);
                break;
            case 3:
                d[i] = uint16_t((rng() & 0x8000) | (0x4000 + rng() % 512));
                break;
            case 4:
                d[i] = i % 3 == 0 ? 0x7f7f : 0xff7f;
                break;
            case 5:
                d[i] = uint16_t(rng());
                break;
            default:
                abort();
            }
        }
        b.write(d);
    };
    for (int pattern = 0; pattern < 6; pattern++) {
        init(q, pattern);
        init(k, pattern);
        init(v, pattern);
        init(past_k, pattern);
        init(past_v, pattern);
        for (int rows = 1; rows <= 8; rows++)
            for (int causal = 0; causal <= 1; causal++) {
                for (int p : {0,   1,    3,    7,    13,   31,   32,   33,   64,   127,  128,  257,
                              512, 1023, 1024, 1025, 2040, 2047, 2048, 2049, 4095, 4096, 65001}) {
                    if (pattern && p != 1 && p != 33 && p != 2047 && p != 65001)
                        continue;
                    pos.write({p});
                    vector<Case> cases = {
                        {"cuda",
                         [&]() {
                             check(bl_df_swa_attn(q.addr(), k.addr(), v.addr(), past_k.addr(), past_v.addr(),
                                                  pos.addr(), rows, causal, out.addr()));
                         }},
                        {"cuda_one",
                         [&]() {
                             launch(nf, rows * 32, 128, 2080, q.addr(), k.addr(), v.addr(), past_k.addr(),
                                    past_v.addr(), pos.addr(), rows, causal, out.addr());
                         }},
                        {"blood", [&]() {
                             launch(fn, rows * 32, 128, 2080, q.addr(), k.addr(), v.addr(), past_k.addr(),
                                    past_v.addr(), pos.addr(), rows, causal, out.addr());
                         }}};
                    vector<uint16_t> ref;
                    for (auto &c : cases) {
                        out.poison(rows * hq, c.name == "cuda");
                        c.run();
                        check(bl_sync());
                        auto got = out.checked(rows * hq);
                        if (c.name == "cuda")
                            ref = got;
                        else {
                            if (ref != got)
                                fprintf(stderr, "window pattern=%d rows=%d causal=%d pos=%d\n", pattern, rows,
                                        causal, p);
                            verify(c.name.c_str(), ref, got);
                        }
                    }
                    if (!pattern && rows == 8 && !causal &&
                        (p == 0 || p == 32 || p == 128 || p == 512 || p == 1024 || p == 2048 || p == 65001) &&
                        rounds)
                        bench("window", rows, p, cases, 16, 8);
                }
            }
    }
}
