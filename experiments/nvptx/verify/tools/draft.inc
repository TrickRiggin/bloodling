static void draft_test() {
    constexpr int H = 2304;
    auto hidden = blood.kernel("blood_df_hidden");
    auto norm = blood.kernel("blood_df_norm");
    auto rope = blood.kernel("blood_df_rope");
    auto ctx = blood.kernel("blood_df_context");
    auto seed = blood.kernel("blood_df_embed");
    auto prep = blood.kernel("blood_df_prepare");
    auto finish = blood.kernel("blood_df_finish");
    auto restore = blood.kernel("blood_restore");
    Buffer<uint16_t> raw(1024 * H), nw(H), kn(128), qn(128), q(8 * 4096), k(8 * 1024), v(8 * 1024);
    Buffer<uint16_t> kr(2048 * 1024), vr(2048 * 1024), x(8 * H), y(1024 * H), base(4 * H), proj(576 * 8);
    Buffer<uint64_t> pos(1), anchor(1);
    Buffer<float> en(H);
    bfloat(raw);
    bfloat(nw);
    bfloat(kn);
    bfloat(qn);
    bfloat(base);
    bfloat(proj);
    normal(en);
    Buffer<uint16_t> w(256 * H);
    Buffer<float> proj_out(8 * 256);
    bfloat(w);
    for (int m = 1; m <= 8; m++) {
        int n = m * 256;
        proj_out.poison(n, true);
        check(bl_df_linear(raw.addr(), m, H, w.addr(), 0, 256, 0, proj_out.addr()));
        check(bl_sync());
        auto ref = proj_out.checked(n);
        proj_out.poison(n, false);
        launch(hidden, 16, 256, 4096, raw.addr(), m, w.addr(), proj_out.addr());
        check(bl_sync());
        verify("draft-hidden", ref, proj_out.checked(n));
    }
    anchor.write({55});
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 13, 127, 512, 1024}) {
        int n = m * H;
        y.poison(n, true);
        check(bl_df_rmsnorm(raw.addr(), nw.addr(), m, H, y.addr()));
        check(bl_sync());
        auto ref = y.checked(n);
        y.poison(n, false);
        launch(norm, m, 256, 32, raw.addr(), nw.addr(), H, y.addr());
        check(bl_sync());
        verify("draft-norm", ref, y.checked(n));
        if (m > 8)
            continue;
        for (int on : {0, 1}) {
            vector<uint16_t> refx, refy;
            for (int r : {1, 0}) {
                x.poison(n, r);
                y.poison(n, r);
                if (r)
                    check(bl_df_embed_block(raw.addr(), en.addr(), on, anchor.addr(), 12, nw.addr(), m,
                                            x.addr(), y.addr()));
                else
                    launch(seed, m, 256, 64, raw.addr(), en.addr(), on, anchor.addr(), int64_t(12), nw.addr(),
                           x.addr(), y.addr());
                check(bl_sync());
                if (r) {
                    refx = x.checked(n);
                    refy = y.checked(n);
                } else {
                    verify("draft-embed", refx, x.checked(n));
                    verify("draft-embed-ln", refy, y.checked(n));
                }
            }
        }
        y.poison(n, true);
        check(bl_df_conv_prepare(raw.addr(), proj.addr(), base.addr(), m, y.addr()));
        check(bl_sync());
        ref = y.checked(n);
        y.poison(n, false);
        grid(prep, 9, m, 256, 0, raw.addr(), proj.addr(), base.addr(), y.addr());
        check(bl_sync());
        verify("draft-prep", ref, y.checked(n));
        bfloat(x);
        auto initial = x.read(n);
        for (int start = 0; start < 2 && start < m; start++) {
            vector<uint16_t> refx, refy;
            for (int r : {1, 0}) {
                x.protect(n);
                x.write(initial);
                y.poison(n - start * H, r);
                if (r)
                    check(bl_df_conv_finish_add_rmsnorm(raw.addr(), proj.addr(), base.addr(), x.addr(),
                                                        nw.addr(), m, start, y.addr()));
                else
                    launch(finish, m, 256, 32, raw.addr(), proj.addr(), base.addr(), x.addr(), nw.addr(),
                           start, y.addr());
                check(bl_sync());
                if (r) {
                    refx = x.checked(n);
                    refy = y.checked(n - start * H);
                } else {
                    verify("draft-res", refx, x.checked(n));
                    verify("draft-finish", refy, y.checked(n - start * H));
                }
            }
        }
        for (int p : {0, 1, 121, 1023, 2046, 2048, 8191, 32767, 65528}) {
            pos.write({uint64_t(p)});
            vector<uint16_t> rq, rk, rv;
            for (int r : {1, 0}) {
                q.poison(m * 4096, r);
                k.poison(m * 1024, r);
                v.poison(m * 1024, r);
                if (r)
                    check(bl_df_qk_norm_rope(raw.addr(), qn.addr(), kn.addr(), pos.addr(), m, q.addr(),
                                             k.addr(), v.addr()));
                else
                    grid(rope, 40, m, 64, 8, raw.addr(), qn.addr(), kn.addr(), pos.addr(), q.addr(), k.addr(),
                         v.addr());
                check(bl_sync());
                if (r) {
                    rq = q.checked(m * 4096);
                    rk = k.checked(m * 1024);
                    rv = v.checked(m * 1024);
                } else {
                    if (rq != q.read(m * 4096) || rk != k.read(m * 1024))
                        fprintf(stderr, "rotary pos=%d m=%d\n", p, m);
                    verify("rotary-q", rq, q.checked(m * 4096));
                    verify("rotary-k", rk, k.checked(m * 1024));
                    verify("rotary-v", rv, v.checked(m * 1024));
                }
            }
        }
    }
    for (int m : {1, 8, 109, 1024})
        for (int p : {0, 2046, 64512}) {
            vector<uint16_t> rk, rv;
            for (int r : {1, 0}) {
                kr.poison(kr.n, true);
                vr.poison(vr.n, true);
                if (r)
                    check(bl_df_ctx_kv_write(raw.addr(), kn.addr(), p, m, kr.addr(), vr.addr()));
                else
                    grid(ctx, 8, m, 64, 8, raw.addr(), kn.addr(), uint64_t(p), kr.addr(), vr.addr());
                check(bl_sync());
                if (r) {
                    rk = kr.checked(kr.n);
                    rv = vr.checked(vr.n);
                } else {
                    auto ck = kr.checked(kr.n), cv = vr.checked(vr.n);
                    if (ck != rk)
                        verify("context-k", rk, ck);
                    if (cv != rv)
                        verify("context-v", rv, cv);
                    for (int j = 0; j < m; j++) {
                        int offset = ((p + j) & 2047) * 1024;
                        verify("ctx-k", vector<uint16_t>(rk.begin() + offset, rk.begin() + offset + 1024),
                               vector<uint16_t>(ck.begin() + offset, ck.begin() + offset + 1024));
                        verify("ctx-v", vector<uint16_t>(rv.begin() + offset, rv.begin() + offset + 1024),
                               vector<uint16_t>(cv.begin() + offset, cv.begin() + offset + 1024));
                    }
                }
            }
        }
    Buffer<uint64_t> tabs(4 * 48);
    Buffer<float> history((1024 + 2304) * 2 * 48 * 14);
    normal(history);
    auto init = history.read(history.n);
    vector<uint64_t> addresses;
    uint64_t addr = history.addr();
    for (int i = 0; i < 192; i++) {
        addresses.push_back(addr);
        addr += 14 * 4 * (i < 96 ? 1024 : 2304);
    }
    tabs.write(addresses);
    auto a = tabs.addr(), b = a + 384, c = b + 384, d = c + 384;
    for (int n = 0; n < 8; n++) {
        history.write(init);
        check(bl_rollback_convs(a, b, c, d, n));
        check(bl_sync());
        auto ref = history.checked(history.n);
        history.write(init);
        grid(restore, 48, 12, 256, 0, a, b, c, d, n);
        check(bl_sync());
        auto got = history.checked(history.n);
        if (ref != got)
            verify("rollback-all", ref, got);
        for (auto p : addresses) {
            int i = (p - history.addr()) / 4;
            int extent = i < 96 * 1024 * 14 ? 3 * 1024 : 3 * 2304;
            verify("rollback", vector<float>(ref.begin() + i, ref.begin() + i + extent),
                   vector<float>(got.begin() + i, got.begin() + i + extent));
        }
    }
}
