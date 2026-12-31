// Same layouts as the 2,304-wide target/draft output embedding.
// Inputs have a fixed seed and normal BF16 values, plus adversarial
// patterns in small cases. Full rows exceed the GPU's cache capacity.
static void head_test() {
    const int h = 2304, vocab = 200058;
    Buffer<uint8_t> weights(size_t(h) * vocab);
    Buffer<uint16_t> x(8 * h);
    Buffer<float> scale(vocab), scores(8 * vocab + 32);
    auto raw = blood.kernel("blood_head_raw"), cap = blood.kernel("blood_head");
    Image control;
    control.load("tiled.cubin");
    scores.poison(65536, true);
    launch(control.kernel("cuda_cap_test"), 256, 256, 0, scores.addr());
    check(bl_sync());
    auto table = scores.checked(65536);
    scores.poison(65536, false);
    launch(blood.kernel("blood_cap_test"), 256, 256, 0, scores.addr());
    check(bl_sync());
    verify("cap", table, scores.checked(65536));
    vector<uint8_t> w(weights.n);
    vector<uint16_t> inputs(x.n);
    vector<float> scales(vocab);
    for (size_t i = 0; i < w.size(); i += 4) {
        uint32_t v = rng();
        for (int k = 0; k < 4; k++) {
            auto val = uint8_t(v >> (8 * k));
            w[i + k] = (val & 127) == 127 ? 0 : val;
        }
    }
    weights.write(w);
    for (int pattern = 0; pattern < 3; pattern++) {
        for (auto &s : scales)
            s = (rng() % 2048 + 1) / 65536.0f;
        for (auto &b : inputs)
            b = uint16_t((rng() & 0x8000) | (0x3c00 + rng() % 1536));
        if (pattern == 1) {
            const uint16_t bits[] = {0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81};
            for (size_t i = 0; i < inputs.size(); i++)
                inputs[i] = bits[i % 10];
            for (size_t i = 0; i < 513 * h; i++)
                w[i] = uint8_t(i);
            weights.write(w);
        } else if (pattern == 2) {
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < h; i++)
                    inputs[j * h + i] = uint16_t(j == 0   ? 0
                                                 : j == 1 ? 0x8000
                                                 : j == 2 ? 1
                                                 : j == 3 ? 0x8001
                                                 : j == 4 ? 0x7f7f
                                                 : j == 5 ? 0x7f80
                                                 : j == 6 ? 0x7fc1
                                                          : 0x0000);
            for (int i = 0; i < 513 * h; i++)
                w[i] = uint8_t(0x30 + i % 12);
            weights.write(w);
        }
        x.write(inputs);
        scale.write(scales);
        for (int n : {1, 3, 15, 16, 17, 31, 33, 63, 127, 129, 255, 513, vocab}) {
            if (n == vocab && pattern)
                continue;
            for (bool apply : {false, true})
                for (int m = 1; m <= 8; m++) {
                    auto fn = apply ? cap : raw;
                    vector<Case> cases = {
                        {"cuda",
                         [&]() {
                             check((apply ? bl_head : bl_head_raw)(x.addr(), m, weights.addr(), scale.addr(),
                                                                   n, scores.addr()));
                         }},
                        {"nvvm", [&]() {
                             launch(fn, (n + 15) / 16, 192, 3072, x.addr(), m, weights.addr(), scale.addr(),
                                    n, scores.addr());
                         }}};
                    vector<float> ref;
                    for (auto &c : cases) {
                        scores.poison(m * n, c.name == "cuda");
                        c.run();
                        check(bl_sync());
                        auto got = scores.checked(m * n);
                        if (c.name == "cuda")
                            ref = got;
                        else
                            verify(c.name.c_str(), ref, got);
                    }
                    if (n == vocab && rounds)
                        bench(apply ? "head" : "head_raw", m, n, cases, 12, 4);
                }
        }
    }
}
