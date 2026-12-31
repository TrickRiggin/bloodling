static void mix_test() {
    constexpr int H = 2304, N = H * 8;
    Buffer<uint64_t> tabs(5);
    Buffer<float> b(N * 5), base(N), update(N), q(H * 4), norm(H * 4), p(N), z(N * 4);
    Buffer<uint16_t> y(N * 4), tap(N * 4);
    normal(b);
    normal(base);
    normal(update);
    normal(norm);
    vector<uint64_t> blocks;
    for (int i = 0; i < 5; i++)
        blocks.push_back(b.addr() + 4 * i * N);
    tabs.write(blocks);
    for (int nb = 0; nb <= 5; nb++) {
        auto fn = blood.kernel(("blood_mix" + to_string(nb)).c_str());
        for (int m : {1, 2, 3, 4, 5, 6, 7, 8})
            for (int nq : {1, 3, 4})
                for (int kind = 0; kind < 4; kind++) {
                    normal(q, kind == 2 ? 30.f : 1.f);
                    uint64_t queries = (!nb && nq == 1 && kind == 0) ? 0 : q.addr();
                    uint64_t a = kind == 2 ? 0 : base.addr(), u = kind == 1 ? 0 : update.addr();
                    int64_t stride = kind ? H * 4 : -H * 4;
                    uint64_t bf = kind == 3 ? 0 : y.addr(), fp = kind == 2 ? 0 : z.addr();
                    int n = H * m * nq;
                    vector<Case> cases = {{"cuda",
                                           [&]() {
                                               check(bl_mix(tabs.addr(), nb, a, u, p.addr(), queries, nq,
                                                            norm.addr(), bf, fp, tap.addr(), stride, m));
                                           }},
                                          {"nvvm", [&]() {
                                               grid(fn, m, nq, 192, 336, tabs.addr(), a, u, p.addr(), queries,
                                                    norm.addr(), bf, fp, tap.addr(), stride, m);
                                           }}};
                    vector<float> ref_p, ref_z;
                    vector<uint16_t> ref_y, ref_t;
                    for (auto &c : cases) {
                        bool ref = c.name == "cuda";
                        p.poison(m * H, ref);
                        z.poison(n, fp ? ref : true);
                        y.poison(n, bf ? ref : true);
                        tap.poison(H * m * 4, true);
                        c.run();
                        check(bl_sync());
                        auto partial = p.checked(m * H);
                        auto v = z.checked(n);
                        auto w = y.checked(n);
                        auto t = tap.checked(H * m * 4);
                        if (ref) {
                            ref_p = partial;
                            ref_z = v;
                            ref_y = w;
                            ref_t = t;
                        } else {
                            if (ref_p != partial || ref_z != v || ref_y != w || ref_t != t)
                                fprintf(stderr, "mix %d blocks m=%d q=%d kind=%d\n", nb, m, nq, kind);
                            verify("partial", ref_p, partial);
                            if (fp)
                                verify("result", ref_z, v);
                            if (bf)
                                verify("normal", ref_y, w);
                            verify("tap", ref_t, t);
                        }
                    }
                    if (rounds && kind == 2 && nq == 1 && (nb == 1 || nb == 4) && (m == 1 || m == 8))
                        bench("mix", m, nb, cases, 16, 16);
                }
    }
}
