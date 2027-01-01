#include "prompt.h"
#include <numeric>
static void pmoe_test() {
    Prompt lab;
    lab.init(blood);
    constexpr int H = 2304, I = 1152, E = 128;
    Buffer<uint16_t> x(1024 * H), act(8192 * I), tmp(8192 * H);
    Buffer<int32_t> idx(8192), slots(512 + 8192);
    Buffer<float> wts(8192), red(1024 * H), factor_a(E), factor_b(E), conv(H * 4), state(H * 14),
        out(H * 1024);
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
    vector<int32_t> routes(8192);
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
        for (int pattern = 0; pattern < 4; pattern++) {
            // Keep the first three fixtures and their PRNG stream unchanged.
            // The last one reuses finite inputs with deterministic routing.
            if (pattern != 3)
                for (auto &v : inputs)
                    v = uint16_t((rng() & 0x8000) | (0x3c00 + (rng() % 1024)));
            x.write(inputs);
            vector<int> choices(E);
            iota(choices.begin(), choices.end(), 0);
            for (int r = 0; r < 1024; r++) {
                if (pattern != 3)
                    shuffle(choices.begin(), choices.end(), rng);
                for (int k = 0; k < 8; k++) {
                    int j = r * 8 + k;
                    if (pattern == 3) {
                        // Both sides of the 32-row dispatch and 64-row split,
                        // including a 32/33-row tail after a full tile.
                        constexpr int visits[] = {31, 32, 33, 63, 64, 65, 96, 97};
                        routes[j] = r < visits[k] ? k : 8 + j % (E - 8);
                    } else {
                        routes[j] = pattern == 1 ? 127 - k : pattern == 2 ? 127 - (j % 128) : choices[k];
                    }
                }
            }
            idx.write(routes);
            for (int m : {9, 13, 31, 32, 33, 63, 64, 65, 123, 255, 256, 257, 512, 1023, 1024}) {
                int record = 0;
                check(bl_set_spec_record(record));
                vector<Case> cases = {{"cuda",
                                       [&]() {
                                           check(bl_moe(x.addr(), m, idx.addr(), wts.addr(), wa.addr(),
                                                        sa.addr(), fa, wb.addr(), sb.addr(), fb, fmt,
                                                        conv.addr(), state.addr(), act.addr(), out.addr()));
                                       }},
                                      {"nvvm", [&]() {
                                           lab.experts(slots.addr(), tmp.addr(), red.addr(), x.addr(), m,
                                                       idx.addr(), wts.addr(), wa.addr(), sa.addr(), fa,
                                                       wb.addr(), sb.addr(), fb, fmt, conv.addr(),
                                                       state.addr(), act.addr(), out.addr(), 0);
                                       }}};
                vector<uint16_t> a;
                vector<float> s, o;
                for (auto &c : cases) {
                    bool ref = c.name == "cuda";
                    slots.poison(slots.n, ref);
                    tmp.poison(m * 8 * H, ref);
                    red.poison(m * H, ref);
                    act.poison(m * 8 * I, ref);
                    out.poison(m * H, ref);
                    state.write(initial);
                    c.run();
                    check(bl_sync());
                    slots.intact(slots.n);
                    tmp.intact(m * 8 * H);
                    red.intact(m * H);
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
                if (rounds && pattern == 0 && (m == 64 || m == 256 || m == 512 || m == 1024)) {
                    int unique = 0;
                    for (int i = 0; i < E; i++)
                        unique += count(routes.begin(), routes.begin() + m * 8, i) > 0;
                    bench(fmt ? "mxfp8" : "nvfp4", m, unique, cases, 2, 2);
                }
            }
        }
    }
    check(bl_set_spec_record(0));
}
