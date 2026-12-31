#include <math.h>

extern "C" __global__ void cuda_tau_test(float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float r = float(i + 1) / 8192.f;
    out[i] = r > 1.f ? 1.f + .1f * logf(r) : 1.f;
}

// Mirror the two-pass Blood schedule as an independent NVCC control.
#include <cstdint>

struct Pair {
    float value;
    unsigned id;
};

__device__ __forceinline__ Pair reduce(Pair best, int d) {
    for (; d; d >>= 1) {
        float v = __shfl_down_sync(0xffffffff, best.value, d);
        unsigned id = __shfl_down_sync(0xffffffff, best.id, d);
        if (v > best.value || (v == best.value && id < best.id))
            best = {v, id};
    }
    return best;
}
__device__ __forceinline__ Pair finish(Pair p) {
    extern __shared__ unsigned smem[];
    auto *values = reinterpret_cast<float *>(smem);
    unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    p = reduce(p, 16);
    if (lane == 0) {
        values[warp] = p.value;
        smem[warp + 8] = p.id;
    }
    __syncthreads();
    if (!warp)
        p = reduce({values[lane & 7], smem[(lane & 7) + 8]}, 4);
    return p;
}
extern "C" __global__ void __launch_bounds__(256)
    cuda_stripes(const float *scores, unsigned n, Pair *scratch) {
    unsigned b = blockIdx.x;
    uint64_t base = uint64_t(b >> 8) * n;
    Pair best = {-1e38f, 0};
    for (unsigned i = (b & 255) * 256 + threadIdx.x; i < n; i += 65536) {
        float v = scores[base + i];
        if (v > best.value)
            best = {v, i};
    }
    best = finish(best);
    if (!threadIdx.x)
        scratch[b] = best;
}
extern "C" __global__ void __launch_bounds__(256) cuda_merge(const Pair *scratch, int64_t *output) {
    unsigned b = blockIdx.x;
    Pair best = finish(scratch[b * 256 + threadIdx.x]);
    if (!threadIdx.x)
        output[b] = best.id;
}

#include <cuda_bf16.h>
#include "window.cuh"
#include "router.cuh"
extern "C" __global__ void cuda_cap_test(float *out) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    float dot = __bfloat162float(__float2bfloat16_rn(__uint_as_float(id << 16)));
    out[id] = 30.0f * tanhf(dot / 30.0f);
}

extern "C" __global__ void cuda_gumbel_test(float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float u = float(i) * (1.f / 16777216.f);
    u = fminf(fmaxf(u, 1e-7f), 1.f - 1e-7f);
    out[i] = -logf(-logf(u));
}
