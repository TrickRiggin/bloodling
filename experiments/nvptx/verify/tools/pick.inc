static void pick_test() {
    auto best = blood.kernel("blood_df_best");
    auto merge = blood.kernel("blood_df_merge");
    auto choose = blood.kernel("blood_df_path");
    constexpr int N = 200058;
    Buffer<float> scores(8 * N), v(8 * 16), tmp(8 * 2048), proj(7 * 256);
    Buffer<int32_t> idx(8 * 16), map(8 * 2048);
    Buffer<uint64_t> anchor(1), out(7), width(1);
    Buffer<uint16_t> pred(2048 * 256), next(2048 * 256);
    for (int n : {16, 17, 255, 256, 257, 1025, 32767, N, 262144}) {
        int mmax = min(8, (8 * N) / n);
        for (int pattern = 0; pattern < 4; pattern++) {
            vector<float> z(n * mmax);
            for (int i = 0; i < n * mmax; i++) {
                z[i] = float(int(rng() % 200000) - 100000) / 4096.f;
                if (pattern == 1)
                    z[i] = (i & 1) ? -0.f : 0.f;
                if (pattern == 2)
                    z[i] = float(i % 7);
                if (pattern == 3)
                    z[i] = (i % n == 2 ? NAN : (i % 73 == 8 ? INFINITY : (i % 31 == 0 ? -INFINITY : z[i])));
            }
            scores.write(z);
            for (int m : {1, 3, 7, 8}) {
                if (m > mmax)
                    continue;
                vector<Case> cases = {
                    {"cuda", [&]() { check(bl_df_topk16(scores.addr(), m, n, v.addr(), idx.addr())); }},
                    {"nvvm", [&]() {
                         grid(best, 128, m, 256, 64, scores.addr(), n, tmp.addr(), map.addr());
                         grid(merge, 1, m, 256, 64, tmp.addr(), map.addr(), v.addr(), idx.addr());
                     }}};
                vector<float> rv;
                vector<int32_t> ri;
                for (auto &c : cases) {
                    bool ref = c.name == "cuda";
                    v.poison(m * 16, ref);
                    idx.poison(m * 16, ref);
                    tmp.poison(m * 2048, ref);
                    map.poison(m * 2048, ref);
                    c.run();
                    check(bl_sync());
                    tmp.intact(m * 2048);
                    map.intact(m * 2048);
                    auto got = v.checked(m * 16);
                    auto ids = idx.checked(m * 16);
                    if (ref) {
                        rv = got;
                        ri = ids;
                    } else {
                        if (ri != ids)
                            fprintf(stderr, "m=%d n=%d pattern=%d\n", m, n, pattern);
                        verify("scores", rv, got);
                        verify("ids", ri, ids);
                    }
                }
                if (rounds && m == 7 && n == N && pattern == 0)
                    bench("top16", m, n, cases, 12, 8);
            }
        }
    }
    anchor.write({1637});
    for (int pat = 0; pat < 18; pat++) {
        bfloat(pred);
        bfloat(next);
        normal(proj, pat % 2 == 0 ? .1f : 10.f);
        normal(v, pat == 0 ? 0.f : 12.f);
        vector<int32_t> ids(128);
        for (int i = 0; i < 128; i++)
            ids[i] = rng() % 2048;
        idx.write(ids);
        for (float cap : {0.f, 30.f})
            for (int n = 1; n <= 7; n++) {
                vector<Case> cases = {
                    {"cuda",
                     [&]() {
                         check(bl_df_select_path(v.addr(), idx.addr(), proj.addr(), pred.addr(), next.addr(),
                                                 anchor.addr(), n, cap, out.addr()));
                     }},
                    {"nvvm", [&]() {
                         launch(choose, 1, 512, 68, v.addr(), idx.addr(), proj.addr(), pred.addr(),
                                next.addr(), anchor.addr(), n, cap, out.addr(), uint64_t(0));
                     }}};
                vector<uint64_t> prev;
                for (auto &c : cases) {
                    bool ref = c.name == "cuda";
                    out.poison(n, ref);
                    c.run();
                    check(bl_sync());
                    auto got = out.checked(n);
                    if (ref)
                        prev = got;
                    else
                        verify("path", prev, got);
                }
                width.poison(1, false);
                launch(choose, 1, 512, 68, v.addr(), idx.addr(), proj.addr(), pred.addr(), next.addr(),
                       anchor.addr(), n, cap, out.addr(), width.addr());
                check(bl_sync());
                verify("adaptive-path", prev, out.checked(n));
                auto w = width.checked(1)[0];
                if (w == 0 || w > uint64_t(n + 1))
                    abort();
                if (rounds && n == 7 && cap == 30.f && pat == 1)
                    bench("path", n, 16, cases, 16, 8);
            }
    }
}
