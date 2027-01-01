#include "attention.h"
static void attn_test() {
    Attention a;
    a.init(blood);
    Image cuda;
    cuda.load("tiled.cubin");
    Buffer<float> factors(65536);
    factors.poison(factors.n, true);
    launch(cuda.kernel("cuda_tau_test"), 256, 256, 0, factors.addr());
    check(bl_sync());
    auto factor = factors.checked(factors.n);
    factors.poison(factors.n, false);
    launch(blood.kernel("blood_tau_test"), 256, 256, 0, factors.addr());
    check(bl_sync());
    verify("tau", factor, factors.checked(factors.n));
    constexpr int cap = 32768 + 8, taps = 14 * 1024;
    Buffer<float> p(8664 * 8), qs(3072), rs(384), rel(16384), wk(4096), wv(4096);
    Buffer<float> ks(taps), vs(taps);
    Buffer<uint16_t> k(cap * 1024), v(cap * 1024), out(3072 * 8);
    Buffer<uint64_t> tags(2048), pos(1);
    Buffer<uint8_t> tmp(Attention::bytes);
    normal(rel, 0.2f);
    normal(wk);
    normal(wv);
    bfloat(k);
    bfloat(v);
    auto k0 = k.read(k.n), v0 = v.read(v.n);
    normal(ks);
    normal(vs);
    auto k_old = ks.read(taps), v_old = vs.read(taps);
    for (int full : {0, 1})
        // Eight splits, four warps per split. Exercise the prologue, last
        // complete four-key group, lookahead and scalar tail across widths.
        for (int base : {0, 1, 7, 31, 95, 96, 123, 127, 128, 223, 224, 255, 256,
                         1023, 1024, 2045, 2048, 8191, 8905, 32768}) {
            int cols = full ? 8664 : 8600, rows = full ? max(9216, base + 8) : 2048;
            k.protect(rows * 1024);
            v.protect(rows * 1024);
            pos.write({uint64_t(base)});
            vector<uint64_t> slots(2048, UINT64_MAX);
            for (int i = 0; i < base; i++)
                if (i % 29 != 7)
                    slots[i % 2048] = i;
            normal(p, base % 2 == 0 ? 2.f : 6.f);
            normal(qs, base % 2 == 0 ? 1.f : 2.f);
            normal(rs, base % 2 == 0 ? 1.f : 2.f);
            for (int m = 1; m <= 8; m++) {
                int record = m % 2;
                check(bl_set_spec_record(record));
                auto tag = full ? 0 : tags.addr();
                int n = m * 3072;
                vector<Case> cases = {
                    {"cuda",
                     [&]() {
                         check(bl_attn_decode(p.addr(), m, cols, full, qs.addr(), rs.addr(), rel.addr(),
                                              wk.addr(), wv.addr(), ks.addr(), vs.addr(), k.addr(), v.addr(),
                                              tag, rows, pos.addr(), 0, 0, out.addr()));
                     }},
                    {"nvvm", [&]() {
                         a.run(tmp.addr(), record, p.addr(), m, cols, full, qs.addr(), rs.addr(), rel.addr(),
                               wk.addr(), wv.addr(), ks.addr(), vs.addr(), k.addr(), v.addr(), tag, rows,
                               pos.addr(), out.addr());
                     }}};
                vector<uint16_t> ref_k, ref_v, ref_o;
                vector<float> ref_ks, ref_vs;
                vector<uint64_t> ref_t;
                for (auto &c : cases) {
                    bool ref = c.name == "cuda";
                    tags.write(slots);
                    ks.write(k_old);
                    vs.write(v_old);
                    check(
                        cudaMemcpyAsync(k.ptr, k0.data(), rows * 2048, cudaMemcpyHostToDevice, bl::g_stream));
                    check(
                        cudaMemcpyAsync(v.ptr, v0.data(), rows * 2048, cudaMemcpyHostToDevice, bl::g_stream));
                    out.poison(n, ref);
                    tmp.poison(tmp.n, ref);
                    c.run();
                    check(bl_sync());
                    tmp.intact(tmp.n);
                    auto cur_k = k.checked(rows * 1024), cur_v = v.checked(rows * 1024),
                         cur_o = out.checked(n);
                    auto cur_ks = ks.checked(taps), cur_vs = vs.checked(taps);
                    auto cur_t = tags.checked(2048);
                    if (ref) {
                        ref_k = move(cur_k);
                        ref_v = move(cur_v);
                        ref_o = move(cur_o);
                        ref_ks = move(cur_ks);
                        ref_vs = move(cur_vs);
                        ref_t = move(cur_t);
                    } else {
                        if (cur_o != ref_o || cur_k != ref_k || cur_v != ref_v || cur_ks != ref_ks ||
                            cur_vs != ref_vs || cur_t != ref_t)
                            fprintf(stderr, "attn base=%d m=%d full=%d\n", base, m, full);
                        if (cur_k != ref_k)
                            verify("cache-K", ref_k, cur_k);
                        if (cur_v != ref_v)
                            verify("cache-V", ref_v, cur_v);
                        for (int j = 0; j < m; j++) {
                            int i = (base + j) % rows * 1024;
                            verify("slot-K", vector<uint16_t>(ref_k.begin() + i, ref_k.begin() + i + 1024),
                                   vector<uint16_t>(cur_k.begin() + i, cur_k.begin() + i + 1024));
                            verify("slot-V", vector<uint16_t>(ref_v.begin() + i, ref_v.begin() + i + 1024),
                                   vector<uint16_t>(cur_v.begin() + i, cur_v.begin() + i + 1024));
                        }
                        verify("K-taps", ref_ks, cur_ks);
                        verify("V-taps", ref_vs, cur_vs);
                        verify("tags", ref_t, cur_t);
                        verify("attention", ref_o, cur_o);
                    }
                }
                if (rounds && ((full && base == 32768) ||
                               ((m == 1 || m == 4 || m == 8) && (base == 123 || base == 2048 || base == 8905))))
                    bench(full ? "full" : "ring", m, base, cases, 8, 8);
            }
        }
    check(bl_set_spec_record(0));
}
