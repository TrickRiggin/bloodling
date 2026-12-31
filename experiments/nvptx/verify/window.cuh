// Matching algorithm for the CUDA control. Eight cache positions are
// read ahead. Exactly one of the two softmax weights is one for finite
// scores. Use a single expf and keep the ordering of the four FMAs.
namespace window_control {
struct Four {
    float a, b, c, d;
};
__device__ __forceinline__ Four expand(uint64_t p) {
    return {__uint_as_float(unsigned(p) << 16), __uint_as_float(unsigned(p) & 0xffff0000),
            __uint_as_float(unsigned(p >> 16) & 0xffff0000), __uint_as_float(unsigned(p >> 32) & 0xffff0000)};
}
__device__ __forceinline__ float dot(Four q, uint64_t key) {
    Four k = expand(key);
    float v = fmaf(q.a, k.a, q.b * k.b);
    v = fmaf(q.c, k.c, v);
    v = fmaf(q.d, k.d, v);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}
struct Online {
    float high = -1e38f, sum = 0;
    Four acc{};
    __device__ __forceinline__ void push(float score, uint64_t value) {
        Four v = expand(value);
        bool up = score > high;
        float decay = expf(-fabsf(score - high));
        float a = sum > 0 ? (up ? decay : 1.f) : 0.f;
        float w = up ? (isinf(score) ? score - score : 1.f) : decay;
        if (up)
            high = score;
        sum = fmaf(sum, a, w);
        acc.a = fmaf(acc.a, a, w * v.a);
        acc.b = fmaf(acc.b, a, w * v.b);
        acc.c = fmaf(acc.c, a, w * v.c);
        acc.d = fmaf(acc.d, a, w * v.d);
    }
};
} // namespace window_control

extern "C" __global__ void __launch_bounds__(128)
    cuda_window(const uint64_t *queries, const uint64_t *keys, const uint64_t *values, const uint64_t *past_k,
                const uint64_t *past_v, const uint64_t *pos, unsigned rows, unsigned causal,
                __nv_bfloat16 *out) {
    using namespace window_control;
    unsigned t = threadIdx.x, wid = t >> 5, lane = t & 31, b = blockIdx.x;
    uint64_t start = *pos, now = start + (b >> 5);
    uint64_t end = causal ? now + 1 : start + rows;
    unsigned base = ((b & 31) >> 2) * 32 + lane;
    Four q = expand(queries[b * 32 + lane]);
    constexpr float scale = 0.08838834764831845f;
    q = {q.a * scale, q.b * scale, q.c * scale, q.d * scale};
    Online a;
    uint64_t p = (now > 2047 ? now - 2047 : 0) + wid;
    for (; p + 28 < start; p += 32) {
        uint64_t k[8], v[8];
        float s[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int off = ((p + 4 * j) & 2047) * 256 + base;
            k[j] = past_k[off];
            v[j] = past_v[off];
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            s[j] = dot(q, k[j]);
#pragma unroll
        for (int j = 0; j < 8; j++)
            a.push(s[j], v[j]);
    }
    for (; p < start; p += 4) {
        int off = (p & 2047) * 256 + base;
        a.push(dot(q, past_k[off]), past_v[off]);
    }
    for (; p < end; p += 4) {
        int off = (p - start) * 256 + base;
        a.push(dot(q, keys[off]), values[off]);
    }
    extern __shared__ float sm[];
    if (!lane) {
        sm[wid] = a.high;
        sm[4 + wid] = a.sum;
    }
    sm[8 + t * 4] = a.acc.a;
    sm[9 + t * 4] = a.acc.b;
    sm[10 + t * 4] = a.acc.c;
    sm[11 + t * 4] = a.acc.d;
    __syncthreads();
    float high = -1e38f, sum = 0, o = 0;
#pragma unroll
    for (int w = 0; w < 4; w++)
        if (sm[4 + w] > 0 && sm[w] > high)
            high = sm[w];
#pragma unroll
    for (int w = 0; w < 4; w++)
        if (sm[4 + w] > 0) {
            float s = expf(sm[w] - high);
            sum = fmaf(sm[4 + w], s, sum);
            o = fmaf(sm[8 + 128 * w + t], s, o);
        }
    out[b * 128 + t] = __float2bfloat16_rn(o * (sum > 0 ? 1.f / sum : 0.f));
}
