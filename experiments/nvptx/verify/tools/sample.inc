static void sample_test() {
    Image ref;
    ref.load("tiled.cubin");
    constexpr int N = 200058, inputs = 1 << 24;
    Buffer<float> noise(inputs);
    noise.poison(inputs, true);
    launch(ref.kernel("cuda_gumbel_test"), inputs / 256, 256, 0, noise.addr());
    check(bl_sync());
    auto expected = noise.checked(inputs);
    noise.poison(inputs, false);
    launch(blood.kernel("blood_gumbel_test"), inputs / 256, 256, 0, noise.addr());
    check(bl_sync());
    verify("Gumbel", expected, noise.checked(inputs));
    Buffer<float> scores(8 * N);
    Buffer<int64_t> drafts(7), width(1), bonus(1);
    Buffer<int32_t> chosen(1), temp(32 + 8 * 256 * 2);
    auto peak = blood.kernel("blood_sample_max"), residual = blood.kernel("blood_sample_draw");
    auto reduce = blood.kernel("blood_sample_merge");
    const auto pairs = temp.addr() + 128;
    auto sample = blood.kernel("blood_sample_rows"), finish = blood.kernel("blood_sample_finish");
    for (int n : {1, 47, 256, 257, 2533, 8321, 65047, N}) {
        for (int pat = 0; pat < 5; pat++) {
            vector<float> v(n * 8);
            vector<int64_t> proposals(7);
            for (int r = 0; r < 8; r++) {
                for (int i = 0; i < n; i++) {
                    float x = float(int(rng() % 65536) - 32768) / 1024.f;
                    if (pat == 1)
                        x = 0;
                    if (pat == 2)
                        x = float(i % 29);
                    if (pat == 3)
                        x = i % 739 ? -40.f : x;
                    if (pat == 4)
                        x = float(i == r % n ? 18.f : 0.f);
                    v[r * n + i] = x;
                }
                if (r < 7)
                    proposals[r] =
                        r % 2 && pat != 4
                            ? rng() % n
                            : max_element(v.begin() + r * n, v.begin() + (r + 1) * n) - v.begin() - r * n;
            }
            scores.write(v);
            drafts.write(proposals);
            for (int trial = 0; trial < 27; trial++) {
                const int m = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 4 : 8;
                uint64_t dp = m == 1 ? 0 : drafts.addr();
                uint64_t verified = trial % 4 ? width.addr() : 0;
                width.write({1 + int(rng() % m)});
                float t = vector<float>{0.f, 0.01f, 0.35f, 0.9f, 1.f, 1.2f, 2.f}[trial % 7];
                float p = vector<float>{1.f, .9f, .7f, .99999f, 0.f}[(trial / 3) % 5];
                if (trial >= 24) {
                    verified = 0;
                    t = .7f;
                    p = .95f;
                }
                uint64_t seed = trial == 0 ? 0 : uint64_t(rng()) << 32 | rng();
                vector<Case> cases = {{"cuda",
                                       [&]() {
                                           check(bl_sample_round(scores.addr(), m, n, dp, t, p, seed,
                                                                 chosen.addr(), bonus.addr(), verified));
                                       }},
                                      {"nvvm", [&]() {
                                           launch(peak, m * 256, 256, 64, scores.addr(), n, verified, pairs);
                                           launch(sample, m, 256, 34816, scores.addr(), m, n, dp, t, p, seed,
                                                  verified, temp.addr(), pairs);
                                           launch(residual, m * 256, 256, 64, scores.addr(), m, n, dp, t,
                                                  seed, temp.addr(), pairs);
                                           launch(reduce, m, 256, 2048, temp.addr(), pairs);
                                           launch(finish, 1, 1, 0, temp.addr(), m, chosen.addr(),
                                                  bonus.addr());
                                       }}};
                vector<int32_t> acc;
                vector<int64_t> token;
                for (auto &c : cases) {
                    bool ref = c.name == "cuda";
                    temp.poison(32 + m * 256 * 2, ref);
                    chosen.poison(1, ref);
                    bonus.poison(1, ref);
                    c.run();
                    check(bl_sync());
                    auto a = chosen.checked(1);
                    auto b = bonus.checked(1);
                    temp.intact(32 + m * 256 * 2);
                    if (ref) {
                        acc = a;
                        token = b;
                    } else {
                        if (acc != a || token != b)
                            fprintf(stderr, "sample n=%d pattern=%d trial=%d seed=%llu\n", n, pat, trial,
                                    (unsigned long long)seed);
                        verify("accepted", acc, a);
                        verify("bonus", token, b);
                    }
                }
                if (rounds && n == N && pat == 3 && (trial == 11 || trial == 12))
                    bench("sample", m, n, cases, 2, 2);
                if (rounds && n == N && trial == 26 && (pat == 0 || pat == 3 || pat == 4))
                    bench(pat == 0 ? "flat" : pat == 3 ? "sparse" : "peaked", m, n, cases, 2, 2);
            }
        }
    }
}
