#include "pattn.h"
static void pattn_test() {
    // Tight rounding case from an attention sink. Check FP32 bits
    // and the final round-to-even BF16 result separately.
    {
        Buffer<uint32_t> source(4), target(3);
        source.write({0x40abce6c, 0x40906c8c, 0x40c60000, 0xc0676226});
        target.poison(3, false);
        launch(blood.kernel("blood_sink_test"), 1, 1, 0, source.addr(), target.addr());
        check(bl_sync());
        vector<uint32_t> expected{0x3e1705a7, 0xbf088000, 0xbf080000};
        verify("attention-sink", expected, target.checked(3));
    }
    PromptAttention a;
    a.init(blood);
    constexpr int cap = 9216, taps = 14 * 1024;
    Buffer<float> p(8664 * 1024), qs(3072), rs(384), rel(16384), wk(4096), wv(4096);
    Buffer<float> ks(taps), vs(taps);
    Buffer<uint16_t> k(cap * 1024), v(cap * 1024), out(3072 * 1024);
    Buffer<uint64_t> tags(2048), pos(1);
    Buffer<uint8_t> tmp(PromptAttention::bytes);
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
        for (int base : {0, 123, 1024, 2045, 8191}) {
            int cols = full ? 8664 : 8600, rows = full ? cap : 2048;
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
            for (int m : {9, 13, 31, 32, 33, 63, 64, 65, 123, 256, 512, 1024}) {
                int record = 0;
                check(bl_set_spec_record(record));
                auto tag = full ? 0 : tags.addr();
                int n = m * 3072;
                vector<Case> cases = {{"cuda",
                                       [&]() {
                                           check(bl_attn_decode(p.addr(), m, cols, full, qs.addr(), rs.addr(),
                                                                rel.addr(), wk.addr(), wv.addr(), ks.addr(),
                                                                vs.addr(), k.addr(), v.addr(), tag, rows,
                                                                pos.addr(), 0, 0, out.addr()));
                                       }},
                                      {"nvvm", [&]() {
                                           a.run(tmp.addr(), 0, p.addr(), m, cols, full, qs.addr(), rs.addr(),
                                                 rel.addr(), wk.addr(), wv.addr(), ks.addr(), vs.addr(),
                                                 k.addr(), v.addr(), tag, rows, pos.addr(), out.addr());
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
                if (rounds && (m == 64 || m == 256 || m == 1024) && (base == 0 || base == 8191))
                    bench(full ? "full" : "ring", m, base, cases, 2, 2);
            }
        }
    check(bl_set_spec_record(0));
}
