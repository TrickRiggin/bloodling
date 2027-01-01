#include "experts.h"
#include <numeric>
static void moe_test() {
    Experts lab;
    lab.init(blood);
    constexpr int H = 2304, I = 1152, E = 128;
    Buffer<uint16_t> x(8 * H), act(64 * I), tmp(64 * H);
    Buffer<int32_t> idx(64), slots(64 + 8 * 64);
    Buffer<float> wts(64), factor_a(E), factor_b(E), conv(H * 4), state(H * 14), out(H * 8);
    vector<uint16_t> inputs(x.n);
    vector<float> gain(E), weights(wts.n), filter(conv.n), initial(state.n);
    for (auto &f : gain)
        f = float((rng() % 192) + 1) / 16384;
    factor_a.write(gain);
    reverse(gain.begin(), gain.end());
    factor_b.write(gain);
    for (auto &f : weights)
        f = float(rng() % 2048) / 1024;
    wts.write(weights);
    for (auto &f : filter)
        f = float(int(rng() % 2048) - 1024) / 1024;
    conv.write(filter);
    for (auto &f : initial)
        f = float(int(rng() % 2048) - 1024) / 1024;
    vector<int32_t> routes(64);
    for (int fmt = 0; fmt < 2; fmt++) {
        size_t full = size_t(E) * H * H;
        Buffer<uint8_t> wa(fmt ? full : full / 2), wb(wa.n / 2);
        Buffer<uint8_t> sa(fmt ? full / 32 : full / 16), sb(sa.n / 2);
        auto fill = [&](Buffer<uint8_t> &target, bool scale) {
            vector<uint8_t> v(target.n);
            for (size_t i = 0; i < v.size(); i += 4) {
                uint32_t word = rng();
                for (int j = 0; j < 4; j++) {
                    uint8_t z = word >> (8 * j);
                    if (scale)
                        z = fmt ? 116 + (z % 7) : 12 + (z % 52);
                    else if (fmt && (z & 127) == 127)
                        z = 0;
                    v[i + j] = z;
                }
            }
            target.write(v);
        };
        fill(wa, false);
        fill(wb, false);
        fill(sa, true);
        fill(sb, true);
        uint64_t fa = fmt ? 0 : factor_a.addr(), fb = fmt ? 0 : factor_b.addr();
        for (int pattern = 0; pattern < 7; pattern++) {
            // The last fixture models the observed number of distinct experts
            // at each verification width. Preserve the original RNG sequence.
            bool shared = pattern == 6;
            for (size_t i = 0; i < x.n; i++) {
                auto &v = inputs[i];
                if (shared) {
                    v = uint16_t(((i & 1) << 15) | (0x3c00 + (i * 257) % 1024));
                    continue;
                }
                v = uint16_t((rng() & 0x8000) | (0x3c00 + (rng() % 1024)));
                if (pattern == 3)
                    v = uint16_t(rng() & 0x807f);
                if (pattern == 4)
                    v = uint16_t(rng());
                if (pattern == 5)
                    v = (i % 3 ? 0x7f7f : 0xff7f);
            }
            x.write(inputs);
            vector<int> choices(E);
            iota(choices.begin(), choices.end(), 0);
            for (int r = 0; r < 8; r++) {
                if (!shared)
                    shuffle(choices.begin(), choices.end(), rng);
                for (int k = 0; k < 8; k++) {
                    int j = r * 8 + k;
                    if (shared) {
                        // Add fresh experts and reuse the rest from earlier
                        // rows. Spread the IDs across the expert table.
                        constexpr int active[] = {0, 8, 12, 16, 19, 22, 25, 27, 30};
                        int added = active[r + 1] - active[r];
                        int id = k < added ? active[r] + k : k - added;
                        routes[j] = (37 * id + 7) % E;
                    } else {
                        routes[j] = pattern == 1 ? 127 - k : pattern == 2 ? 127 - j : choices[k];
                    }
                }
            }
            idx.write(routes);
            for (int m = 1; m <= 8; m++)
                for (int record = 0; record <= 1; record++) {
                    check(bl_set_spec_record(record));
                    vector<Case> cases = {
                        {"cuda",
                         [&]() {
                             check(bl_moe(x.addr(), m, idx.addr(), wts.addr(), wa.addr(), sa.addr(), fa,
                                          wb.addr(), sb.addr(), fb, fmt, conv.addr(), state.addr(),
                                          act.addr(), out.addr()));
                         }},
                        {"nvvm", [&]() {
                             lab.run(slots.addr(), tmp.addr(), x.addr(), m, idx.addr(), wts.addr(), wa.addr(),
                                     sa.addr(), fa, wb.addr(), sb.addr(), fb, fmt, conv.addr(), state.addr(),
                                     act.addr(), out.addr());
                         }}};
                    vector<uint16_t> a;
                    vector<float> s, o;
                    for (auto &c : cases) {
                        bool ref = c.name == "cuda";
                        slots.poison(slots.n, ref);
                        tmp.poison(m * 8 * H, ref);
                        act.poison(m * 8 * I, ref);
                        out.poison(m * H, ref);
                        state.write(initial);
                        c.run();
                        check(bl_sync());
                        slots.intact(slots.n);
                        tmp.intact(m * 8 * H);
                        auto av = act.checked(m * 8 * I);
                        auto sv = state.checked(state.n);
                        auto ov = out.checked(m * H);
                        if (ref) {
                            a = av;
                            s = sv;
                            o = ov;
                        } else {
                            if (a != av || memcmp(s.data(), sv.data(), s.size() * 4) ||
                                memcmp(o.data(), ov.data(), o.size() * 4))
                                fprintf(stderr, "moe fmt=%d pattern=%d rows=%d record=%d\n", fmt, pattern, m,
                                        record);
                            verify("activations", a, av);
                            verify("state", s, sv);
                            verify("output", o, ov);
                        }
                    }
                    if (rounds && record && (pattern == 0 || (shared && m > 1) ||
                                             ((pattern == 1 || pattern == 2) && m == 8))) {
                        int unique = 0;
                        for (int i = 0; i < E; i++)
                            unique += count(routes.begin(), routes.begin() + m * 8, i) > 0;
                        const char *op = shared ? (fmt ? "mxfp8_shared" : "nvfp4_shared")
                                                : (fmt ? "mxfp8" : "nvfp4");
                        bench(op, m, unique, cases, 8, 4);
                    }
                }
        }
    }
    check(bl_set_spec_record(0));
}
