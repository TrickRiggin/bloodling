// In-process A/B. Compile with the host compiler. All GPU code comes
// from the linked Bloodling release or from the named device binaries.
#include "gpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace std;

template <class T> struct Buffer {
    T *ptr;
    size_t n;
    static constexpr size_t guard = 256;
    uint8_t *raw;
    explicit Buffer(size_t n) : n(n) {
        check(cudaMalloc((void **)&raw, n * sizeof(T) + 2 * guard));
        ptr = reinterpret_cast<T *>(raw + guard);
        protect(n);
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        check(bl_sync());
        intact(n);
        check(cudaFree(raw));
    }
    void protect(size_t used) {
        if (used > n)
            abort();
        check(cudaMemsetAsync(raw, 0xd7, guard, bl::g_stream));
        check(cudaMemsetAsync(ptr + used, 0xbd, guard, bl::g_stream));
    }
    void poison(size_t used, bool baseline) {
        protect(used);
        check(cudaMemsetAsync(ptr, baseline ? 0xcd : 0x5a, used * sizeof(T), bl::g_stream));
    }
    void intact(size_t used) const {
        if (used > n)
            abort();
        uint8_t pre[guard], post[guard];
        check(cudaMemcpy(pre, raw, guard, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(post, ptr + used, guard, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < guard; i++)
            if (pre[i] != 0xd7 || post[i] != 0xbd) {
                fprintf(stderr, "Overrun near element count %zu, guard byte %zu\n", used, i);
                abort();
            }
    }
    void write(const vector<T> &src) {
        if (src.size() > n)
            abort();
        check(cudaMemcpyAsync(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, bl::g_stream));
        check(bl_sync());
    }
    vector<T> read(size_t count) const {
        if (count > n)
            abort();
        vector<T> dst(count);
        check(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
    vector<T> checked(size_t count) const {
        intact(count);
        return read(count);
    }
    uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr); }
};

struct Case {
    string name;
    function<void()> run;
    cudaGraphExec_t exec{};
};
static double elapsed(Case &c, int iterations, int unroll) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    check(cudaEventRecord(a, bl::g_stream));
    for (int i = 0; i < iterations; ++i)
        check(cudaGraphLaunch(c.exec, bl::g_stream));
    check(cudaEventRecord(b, bl::g_stream));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return 1000.0 * ms / (iterations * unroll);
}

static int rounds = 8;
static void bench(const char *op, int rows, int size, vector<Case> cases, int iters, int unroll) {
    for (auto &c : cases) {
        cudaGraph_t g{};
        check(cudaStreamBeginCapture(bl::g_stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < unroll; i++)
            c.run();
        check(cudaStreamEndCapture(bl::g_stream, &g));
        check(cudaGraphInstantiate(&c.exec, g, 0));
        check(cudaGraphDestroy(g));
        elapsed(c, 2, unroll);
    }
    static bool warm = false;
    if (!warm) {
        const auto until = chrono::steady_clock::now() + chrono::seconds(2);
        do {
            for (auto &c : cases)
                elapsed(c, iters, unroll);
        } while (chrono::steady_clock::now() < until);
        warm = true;
    }
    // Rotate starting offsets. Reverse the order every second pass.
    for (int r = 0; r < rounds; r++) {
        if (!(r % 2))
            rotate(cases.begin(), cases.begin() + 1, cases.end());
        for (size_t i = 0; i < cases.size(); i++) {
            Case &c = cases[r % 2 ? cases.size() - i - 1 : i];
            double us = elapsed(c, iters, unroll);
            printf("%s,%d,%d,%d,%zu,%s,%.6f\n", op, rows, size, r, i, c.name.c_str(), us);
        }
        fflush(stdout);
    }
    for (auto &c : cases)
        check(cudaGraphExecDestroy(c.exec));
}

static long checks = 0;
static FILE *original, *replacement;
template <typename T> void verify(const char *name, const vector<T> &ref, const vector<T> &cand) {
    if (ref.size() != cand.size())
        abort();
    if (memcmp(ref.data(), cand.data(), ref.size() * sizeof(T))) {
        for (size_t i = 0; i < ref.size(); i++)
            if (memcmp(&ref[i], &cand[i], sizeof(T))) {
                fprintf(stderr, "%s mismatch [%zu] %.10g vs %.10g (0x", name, i, (double)ref[i],
                        (double)cand[i]);
                for (auto p : {&ref[i], &cand[i]}) {
                    for (int k = int(sizeof(T)) - 1; k >= 0; --k)
                        fprintf(stderr, "%02x", ((uint8_t *)p)[k]);
                    fprintf(stderr, " ");
                }
                fprintf(stderr, ")\n");
                break;
            }
        exit(1);
    }
    if (original && (fwrite(ref.data(), sizeof(T), ref.size(), original) != ref.size() ||
                     fwrite(cand.data(), sizeof(T), cand.size(), replacement) != cand.size()))
        abort();
    checks++;
}
static Image blood;
static mt19937 rng(20261231);
static void argmax_test() {
    CUfunction pick = blood.kernel("blood_argmax"), eight = blood.kernel("blood_eight");
    Image nvcc;
    nvcc.load("tiled.cubin");
    auto ns = nvcc.kernel("cuda_stripes"), nm = nvcc.kernel("cuda_merge");
    auto bs = blood.kernel("blood_stripes"), bm = blood.kernel("blood_merge");
    Buffer<int64_t> tmp(1025 * 256);
    const int vocab = 200058;
    Buffer<float> x(8 * vocab);
    Buffer<int64_t> out(1033);
    vector<float> scores(x.n);
    for (auto &s : scores)
        s = float(int(rng() % 2048) - 1024) / 1024;
    for (int n : {1, 3, 15, 31, 33, 63, 127, 129, 255, 256, 257, 513, 2049, 8191, vocab}) {
        for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 17, 31, 32, 64, 65, 127, 128, 257, 512, 1025}) {
            if (n * m > int(x.n))
                continue;
            for (int random = 0; random <= (n == vocab); random++) {
                vector<float> host(scores.begin(), scores.begin() + m * n);
                vector<int64_t> cpu(m, -1);
                for (int j = 0; j < m; j++) {
                    float *v = &host[j * n];
                    if (!random)
                        switch ((j + m + n) % 11) {
                        case 0:
                            fill_n(v, n, -0.0f);
                            v[n - 1] = 0;
                            break;
                        case 1:
                            v[n - 1] = v[n / 2] = INFINITY;
                            break;
                        case 2:
                            v[0] = NAN;
                            v[n - 1] = 2;
                            break;
                        case 3:
                            fill_n(v, n, -INFINITY);
                            break;
                        case 4:
                            fill_n(v, n, NAN);
                            break;
                        case 5:
                            v[n / 3] = v[n - 1] = 2;
                            break;
                        case 6:
                            fill_n(v, n, 0.0f);
                            v[n - 1] = numeric_limits<float>::denorm_min();
                            break;
                        case 7:
                            v[n - 1] = numeric_limits<float>::max();
                            break;
                        case 8:
                            fill_n(v, n, -1e38f);
                            break;
                        }
                    float best = -1e38f;
                    cpu[j] = 0;
                    for (int i = 0; i < n; i++)
                        if (v[i] > best) {
                            best = v[i];
                            cpu[j] = i;
                        }
                }
                x.write(host);
                vector<Case> cases = {
                    {"cuda", [&]() { check(bl_argmax(x.addr(), m, n, out.addr())); }},
                    {"blood", [&]() { launch(pick, m, 256, 2048, x.addr(), n, out.addr()); }},
                    {"eight", [&]() { launch(eight, m, 256, 2048, x.addr(), n, out.addr()); }},
                    {"cuda_tile",
                     [&]() {
                         launch(ns, 256 * m, 256, 64, x.addr(), n, tmp.addr());
                         launch(nm, m, 256, 64, tmp.addr(), out.addr());
                     }},
                    {"blood_tile", [&]() {
                         launch(bs, 256 * m, 256, 64, x.addr(), n, tmp.addr());
                         launch(bm, m, 256, 64, tmp.addr(), out.addr());
                     }}};
                vector<int64_t> ref;
                for (auto &c : cases) {
                    tmp.poison(m * 256, c.name == "cuda_tile");
                    out.poison(m, c.name == "cuda");
                    c.run();
                    check(bl_sync());
                    tmp.intact(m * 256);
                    auto got = out.checked(m);
                    if (c.name == "cuda") {
                        if (cpu != got)
                            fprintf(stderr, "m=%d n=%d\n", m, n);
                        verify("cpu", cpu, got);
                        ref = got;
                    } else
                        verify(c.name.c_str(), ref, got);
                }
                if (random && rounds)
                    bench("argmax", m, n, cases, 20, 32);
            }
        }
    }
}
#include "tools/head.inc"
#include "tools/window.inc"
#include "tools/router.inc"
#include "tools/moe.inc"
#include "tools/dense.inc"
#include "tools/norm.inc"
#include "tools/mix.inc"
#include "tools/attn.inc"
#include "tools/draft.inc"
#include "tools/pick.inc"
#include "tools/pgate.inc"
#include "tools/pdense.inc"
#include "tools/pmoe.inc"
#include "tools/pattn.inc"
#include "tools/sample.inc"
int main(int argc, char **argv) {
    if (argc < 3)
        return 2;
    check(bl_init(0));
    blood.load(argv[1]);
    if (argc > 3)
        rounds = stoi(argv[3]);
    if (getenv("SAVE")) {
        original = fopen("ref.bin", "wb");
        replacement = fopen("candidate.bin", "wb");
        if (!original || !replacement)
            abort();
    }
    puts("op,rows,cols,pass,order,variant,us");
    if (string(argv[2]) == "argmax")
        argmax_test();
    else if (string(argv[2]) == "head")
        head_test();
    else if (string(argv[2]) == "window")
        window_test();
    else if (string(argv[2]) == "router")
        router_test();
    else if (string(argv[2]) == "moe")
        moe_test();
    else if (string(argv[2]) == "dense")
        dense_test();
    else if (string(argv[2]) == "norm")
        norm_test();
    else if (string(argv[2]) == "mix")
        mix_test();
    else if (string(argv[2]) == "attn")
        attn_test();
    else if (string(argv[2]) == "draft")
        draft_test();
    else if (string(argv[2]) == "pick")
        pick_test();
    else if (string(argv[2]) == "pgate")
        pgate_test();
    else if (string(argv[2]) == "pdense")
        pdense_test();
    else if (string(argv[2]) == "pmoe")
        pmoe_test();
    else if (string(argv[2]) == "pattn")
        pattn_test();
    else if (string(argv[2]) == "sample")
        sample_test();
    else
        return 2;
    if (original && (fclose(original) || fclose(replacement)))
        abort();
    fprintf(stderr, "Verified %ld exact comparisons\n", checks);
}
