#include "bl_api.h"
#include "bl_common.cuh"

// Blackwell sm_120a Routed MoE kernels (128 experts, top-8, H=2304, I=1152):
// - Hardware `cvt.rn.f16x2.e2m1x2` (FP4) & `cvt.rn.f16x2.e4m3x2` (FP8), zero local-memory spills
// - M == 1: dedicated low-overhead path with half-warp (16-lane) moe_down_nvfp4 & L2 evict-first ldcs
// - M > 1 (speculative M=8 verify): 1-CTA warp-ballot expert bucketizer + expert-coalesced GEMM
//   that loads each unique active expert's weights ONCE across all tokens in the block (CUDA-Graph safe!)

namespace {

// Scratch buffers allocated lazily once (always warmed before CUDA graph capture)
static __nv_bfloat16 *g_moe_down_tmp = nullptr; // [8, TOP_K, H] BF16
static int32_t *g_u_expert = nullptr;           // [64] unique expert ids
static int32_t *g_u_count = nullptr;            // [64] token count per unique expert (1..8)
static int32_t *g_u_mks = nullptr;              // [64, 8] mk indices per unique expert
static int32_t *g_u_num = nullptr;              // [1] count of unique active experts

static bool ensure_moe_scratch() {
    if (!g_moe_down_tmp) {
        if (cudaMalloc(&g_moe_down_tmp, (size_t)8 * bl::TOP_K * bl::H * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
        if (cudaMalloc(&g_u_expert, 64 * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&g_u_count, 64 * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&g_u_mks, 64 * 8 * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&g_u_num, sizeof(int32_t)) != cudaSuccess) return false;
    }
    return true;
}

// 1-CTA 128-thread expert bucketizer: groups M*8 (m, k) pairs by unique expert id e in 0..127.
// Uses hardware __ballot_sync + __popc prefix sum -> zero atomics, deterministic ascending order, ~1 us!
__global__ void moe_bucket_kernel(const int32_t *__restrict__ idx, int32_t M,
                                  int32_t *__restrict__ u_expert,
                                  int32_t *__restrict__ u_count,
                                  int32_t *__restrict__ u_mks,
                                  int32_t *__restrict__ u_num) {
    int e = threadIdx.x; // 0..127
    int total = M * bl::TOP_K;
    __shared__ int32_t s_idx[64];
    if (e < total) s_idx[e] = idx[e];
    __syncthreads();

    int my_mks[8];
    int my_cnt = 0;
    for (int t = 0; t < total; ++t) {
        if (s_idx[t] == e) {
            if (my_cnt < 8) my_mks[my_cnt++] = t;
        }
    }

    int lane = e & 31;
    int wid = e >> 5;
    unsigned mask = __ballot_sync(0xffffffffu, my_cnt > 0);
    int lane_off = __popc(mask & ((1u << lane) - 1u));
    __shared__ int s_wtot[4];
    if (lane == 0) s_wtot[wid] = __popc(mask);
    __syncthreads();

    int woff = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wid) woff += s_wtot[w];
    }
    int slot = woff + lane_off;
    if (e == 0) u_num[0] = s_wtot[0] + s_wtot[1] + s_wtot[2] + s_wtot[3];

    if (my_cnt > 0) {
        u_expert[slot] = e;
        u_count[slot] = my_cnt;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < my_cnt) u_mks[slot * 8 + j] = my_mks[j];
        }
    }
}

// ---- M == 1 fast path: moe_up NVFP4 ----
__global__ void moe_up_nvfp4_m1_kernel(const __nv_bfloat16 *__restrict__ x,
                                       const int32_t *__restrict__ idx,
                                       const uint8_t *__restrict__ w13,
                                       const uint8_t *__restrict__ w13_scale,
                                       const float *__restrict__ w13_factor,
                                       __nv_bfloat16 *__restrict__ out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + wid;
    int mk = blockIdx.y;
    if (mk >= bl::TOP_K) return;

    __shared__ float xs[bl::H];
    for (int c = threadIdx.x; c < bl::H; c += 256) {
        xs[c] = __bfloat162float(__ldg(x + c));
    }
    __syncthreads();
    if (i >= bl::INTER) return;

    int e = idx[mk];
    constexpr int K_BYTES = bl::H / 2;   // 1152
    constexpr int K_SCALES = bl::H / 16; // 144

    int64_t base_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_BYTES;
    int64_t base_u = base_g + K_BYTES;
    int64_t sbase_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_SCALES;
    int64_t sbase_u = sbase_g + K_SCALES;

    const uint64_t *wg = reinterpret_cast<const uint64_t *>(w13 + base_g);
    const uint64_t *wu = reinterpret_cast<const uint64_t *>(w13 + base_u);
    const uint8_t *sg = w13_scale + sbase_g;
    const uint8_t *su = w13_scale + sbase_u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int blk = lane; blk < K_SCALES; blk += 32) {
        float sc_g = bl::fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = bl::fp8_e4m3_to_f32(__ldg(su + blk));
        uint64_t bg = bl::ldcs_u64(wg + blk);
        uint64_t bu = bl::ldcs_u64(wu + blk);
        const float2 *xp2 = reinterpret_cast<const float2 *>(xs + blk * 16);

        float dot_g = 0.0f, dot_u = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float2 xv = xp2[b];
            float2 fg = bl::fp4x2_to_f32x2((uint32_t)(bg >> (b * 8)));
            float2 fu = bl::fp4x2_to_f32x2((uint32_t)(bu >> (b * 8)));
            dot_g = fmaf(fg.x, xv.x, fmaf(fg.y, xv.y, dot_g));
            dot_u = fmaf(fu.x, xv.x, fmaf(fu.y, xv.y, dot_u));
        }
        acc_g = fmaf(dot_g, sc_g, acc_g);
        acc_u = fmaf(dot_u, sc_u, acc_u);
    }

    float fac = __ldg(w13_factor + e);
    float gate = bl::bf16_round(bl::warp_sum(acc_g) * fac);
    float up   = bl::bf16_round(bl::warp_sum(acc_u) * fac);

    if (lane == 0) {
        float act = bl::softcapf(gate, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gate)
                  * bl::softcapf(up, bl::UP_SOFTCAP);
        out[(int64_t)mk * bl::INTER + i] = bl::to_bf16(act);
    }
}

// ---- M > 1 Expert-Coalesced moe_up NVFP4 (loads each unique expert ONCE for all sharing tokens!) ----
__global__ void moe_up_nvfp4_grouped_kernel(const __nv_bfloat16 *__restrict__ x,
                                            const int32_t *__restrict__ u_expert,
                                            const int32_t *__restrict__ u_count,
                                            const int32_t *__restrict__ u_mks,
                                            const int32_t *__restrict__ u_num,
                                            const uint8_t *__restrict__ w13,
                                            const uint8_t *__restrict__ w13_scale,
                                            const float *__restrict__ w13_factor,
                                            __nv_bfloat16 *__restrict__ out) {
    int u = blockIdx.y;
    if (u >= u_num[0]) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + wid;
    int cnt = u_count[u];
    int e = u_expert[u];

    int mks[8];
    int ms[8];
    for (int t = 0; t < cnt; ++t) {
        int mk = u_mks[u * 8 + t];
        mks[t] = mk;
        ms[t] = mk / bl::TOP_K;
    }

    // Load only the `cnt` sharing tokens' activations into SMEM (<= 36 KB BF16, vectorized uint4)
    __shared__ __nv_bfloat16 xs[8][bl::H];
    for (int t = 0; t < cnt; ++t) {
        const uint4 *src4 = reinterpret_cast<const uint4 *>(x + (int64_t)ms[t] * bl::H);
        uint4 *dst4 = reinterpret_cast<uint4 *>(xs[t]);
        for (int blk = threadIdx.x; blk < bl::H / 8; blk += 256) {
            dst4[blk] = __ldg(src4 + blk);
        }
    }
    __syncthreads();
    if (i >= bl::INTER) return;

    constexpr int K_BYTES = bl::H / 2;   // 1152
    constexpr int K_SCALES = bl::H / 16; // 144

    int64_t base_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_BYTES;
    int64_t base_u = base_g + K_BYTES;
    int64_t sbase_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_SCALES;
    int64_t sbase_u = sbase_g + K_SCALES;

    const uint64_t *wg = reinterpret_cast<const uint64_t *>(w13 + base_g);
    const uint64_t *wu = reinterpret_cast<const uint64_t *>(w13 + base_u);
    const uint8_t *sg = w13_scale + sbase_g;
    const uint8_t *su = w13_scale + sbase_u;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = lane; blk < K_SCALES; blk += 32) {
        float sc_g = bl::fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = bl::fp8_e4m3_to_f32(__ldg(su + blk));
        uint64_t bg = bl::ldcs_u64(wg + blk);
        uint64_t bu = bl::ldcs_u64(wu + blk);

        float2 fg[8], fu[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            fg[b] = bl::fp4x2_to_f32x2((uint32_t)(bg >> (b * 8)));
            fu[b] = bl::fp4x2_to_f32x2((uint32_t)(bu >> (b * 8)));
        }

        int c0 = blk * 16;
        for (int t = 0; t < cnt; ++t) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(xs[t] + c0);
            uint4 x0 = xp[0], x1 = xp[1];
            const __nv_bfloat16 *xb0 = reinterpret_cast<const __nv_bfloat16 *>(&x0);
            const __nv_bfloat16 *xb1 = reinterpret_cast<const __nv_bfloat16 *>(&x1);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float v0 = __bfloat162float(xb0[b * 2 + 0]);
                float v1 = __bfloat162float(xb0[b * 2 + 1]);
                dg = fmaf(fg[b].x, v0, fmaf(fg[b].y, v1, dg));
                du = fmaf(fu[b].x, v0, fmaf(fu[b].y, v1, du));
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float v0 = __bfloat162float(xb1[b * 2 + 0]);
                float v1 = __bfloat162float(xb1[b * 2 + 1]);
                dg = fmaf(fg[4 + b].x, v0, fmaf(fg[4 + b].y, v1, dg));
                du = fmaf(fu[4 + b].x, v0, fmaf(fu[4 + b].y, v1, du));
            }
            acc_g[t] = fmaf(dg, sc_g, acc_g[t]);
            acc_u[t] = fmaf(du, sc_u, acc_u[t]);
        }
    }

    float fac = __ldg(w13_factor + e);
    for (int t = 0; t < cnt; ++t) {
        float gate = bl::bf16_round(bl::warp_sum(acc_g[t]) * fac);
        float up   = bl::bf16_round(bl::warp_sum(acc_u[t]) * fac);
        if (lane == 0) {
            float act = bl::softcapf(gate, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gate)
                      * bl::softcapf(up, bl::UP_SOFTCAP);
            out[(int64_t)mks[t] * bl::INTER + i] = bl::to_bf16(act);
        }
    }
}

// ---- M == 1 fast path: moe_up MXFP8 ----
__global__ void moe_up_mxfp8_m1_kernel(const __nv_bfloat16 *__restrict__ x,
                                       const int32_t *__restrict__ idx,
                                       const uint8_t *__restrict__ w13,
                                       const uint8_t *__restrict__ w13_scale,
                                       __nv_bfloat16 *__restrict__ out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + wid;
    int mk = blockIdx.y;
    if (mk >= bl::TOP_K) return;

    __shared__ float xs[bl::H];
    for (int c = threadIdx.x; c < bl::H; c += 256) {
        xs[c] = __bfloat162float(__ldg(x + c));
    }
    __syncthreads();
    if (i >= bl::INTER) return;

    int e = idx[mk];
    constexpr int K_SCALES = bl::H / 32; // 72
    int64_t base_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * bl::H;
    int64_t base_u = base_g + bl::H;
    int64_t sbase_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_SCALES;
    int64_t sbase_u = sbase_g + K_SCALES;

    const uint4 *wg4 = reinterpret_cast<const uint4 *>(w13 + base_g);
    const uint4 *wu4 = reinterpret_cast<const uint4 *>(w13 + base_u);
    const uint8_t *sg = w13_scale + sbase_g;
    const uint8_t *su = w13_scale + sbase_u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int blk = lane; blk < K_SCALES; blk += 32) {
        float sc_g = bl::ue8m0_to_f32(__ldg(sg + blk));
        float sc_u = bl::ue8m0_to_f32(__ldg(su + blk));
        const float *xp = xs + blk * 32;
        float dot_g = 0.0f, dot_u = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 pg = bl::ldcs_u4(wg4 + blk * 2 + h);
            uint4 pu = bl::ldcs_u4(wu4 + blk * 2 + h);
            uint32_t g32[4] = {pg.x, pg.y, pg.z, pg.w};
            uint32_t u32[4] = {pu.x, pu.y, pu.z, pu.w};
            const float *xh = xp + h * 16;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 g0 = bl::fp8x2_to_f32x2(g32[q]);
                float2 g1 = bl::fp8x2_to_f32x2(g32[q] >> 16);
                float2 u0 = bl::fp8x2_to_f32x2(u32[q]);
                float2 u1 = bl::fp8x2_to_f32x2(u32[q] >> 16);
                dot_g = fmaf(g0.x, xh[q * 4 + 0], fmaf(g0.y, xh[q * 4 + 1], dot_g));
                dot_g = fmaf(g1.x, xh[q * 4 + 2], fmaf(g1.y, xh[q * 4 + 3], dot_g));
                dot_u = fmaf(u0.x, xh[q * 4 + 0], fmaf(u0.y, xh[q * 4 + 1], dot_u));
                dot_u = fmaf(u1.x, xh[q * 4 + 2], fmaf(u1.y, xh[q * 4 + 3], dot_u));
            }
        }
        acc_g = fmaf(dot_g, sc_g, acc_g);
        acc_u = fmaf(dot_u, sc_u, acc_u);
    }

    float gate = bl::bf16_round(bl::warp_sum(acc_g));
    float up   = bl::bf16_round(bl::warp_sum(acc_u));
    if (lane == 0) {
        float act = bl::softcapf(gate, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gate)
                  * bl::softcapf(up, bl::UP_SOFTCAP);
        out[(int64_t)mk * bl::INTER + i] = bl::to_bf16(act);
    }
}

// ---- M > 1 Expert-Coalesced moe_up MXFP8 ----
__global__ void moe_up_mxfp8_grouped_kernel(const __nv_bfloat16 *__restrict__ x,
                                            const int32_t *__restrict__ u_expert,
                                            const int32_t *__restrict__ u_count,
                                            const int32_t *__restrict__ u_mks,
                                            const int32_t *__restrict__ u_num,
                                            const uint8_t *__restrict__ w13,
                                            const uint8_t *__restrict__ w13_scale,
                                            __nv_bfloat16 *__restrict__ out) {
    int u = blockIdx.y;
    if (u >= u_num[0]) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + wid;
    int cnt = u_count[u];
    int e = u_expert[u];

    int mks[8], ms[8];
    for (int t = 0; t < cnt; ++t) {
        int mk = u_mks[u * 8 + t];
        mks[t] = mk;
        ms[t] = mk / bl::TOP_K;
    }

    __shared__ __nv_bfloat16 xs[8][bl::H];
    for (int t = 0; t < cnt; ++t) {
        const uint4 *src4 = reinterpret_cast<const uint4 *>(x + (int64_t)ms[t] * bl::H);
        uint4 *dst4 = reinterpret_cast<uint4 *>(xs[t]);
        for (int blk = threadIdx.x; blk < bl::H / 8; blk += 256) {
            dst4[blk] = __ldg(src4 + blk);
        }
    }
    __syncthreads();
    if (i >= bl::INTER) return;

    constexpr int K_SCALES = bl::H / 32; // 72
    int64_t base_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * bl::H;
    int64_t base_u = base_g + bl::H;
    int64_t sbase_g = ((int64_t)e * (2 * bl::INTER) + (2 * i)) * K_SCALES;
    int64_t sbase_u = sbase_g + K_SCALES;

    const uint4 *wg4 = reinterpret_cast<const uint4 *>(w13 + base_g);
    const uint4 *wu4 = reinterpret_cast<const uint4 *>(w13 + base_u);
    const uint8_t *sg = w13_scale + sbase_g;
    const uint8_t *su = w13_scale + sbase_u;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = lane; blk < K_SCALES; blk += 32) {
        float sc_g = bl::ue8m0_to_f32(__ldg(sg + blk));
        float sc_u = bl::ue8m0_to_f32(__ldg(su + blk));
        float dg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float du[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 pg = bl::ldcs_u4(wg4 + blk * 2 + h);
            uint4 pu = bl::ldcs_u4(wu4 + blk * 2 + h);
            uint32_t g32[4] = {pg.x, pg.y, pg.z, pg.w};
            uint32_t u32[4] = {pu.x, pu.y, pu.z, pu.w};
            float2 fg[8], fu[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                fg[q * 2 + 0] = bl::fp8x2_to_f32x2(g32[q]);
                fg[q * 2 + 1] = bl::fp8x2_to_f32x2(g32[q] >> 16);
                fu[q * 2 + 0] = bl::fp8x2_to_f32x2(u32[q]);
                fu[q * 2 + 1] = bl::fp8x2_to_f32x2(u32[q] >> 16);
            }
            int c0 = blk * 32 + h * 16;
            for (int t = 0; t < cnt; ++t) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(xs[t] + c0);
                uint4 x0 = xp[0], x1 = xp[1];
                const __nv_bfloat16 *xb0 = reinterpret_cast<const __nv_bfloat16 *>(&x0);
                const __nv_bfloat16 *xb1 = reinterpret_cast<const __nv_bfloat16 *>(&x1);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float v0 = __bfloat162float(xb0[b * 2 + 0]);
                    float v1 = __bfloat162float(xb0[b * 2 + 1]);
                    dg[t] = fmaf(fg[b].x, v0, fmaf(fg[b].y, v1, dg[t]));
                    du[t] = fmaf(fu[b].x, v0, fmaf(fu[b].y, v1, du[t]));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float v0 = __bfloat162float(xb1[b * 2 + 0]);
                    float v1 = __bfloat162float(xb1[b * 2 + 1]);
                    dg[t] = fmaf(fg[4 + b].x, v0, fmaf(fg[4 + b].y, v1, dg[t]));
                    du[t] = fmaf(fu[4 + b].x, v0, fmaf(fu[4 + b].y, v1, du[t]));
                }
            }
        }
        for (int t = 0; t < cnt; ++t) {
            acc_g[t] = fmaf(dg[t], sc_g, acc_g[t]);
            acc_u[t] = fmaf(du[t], sc_u, acc_u[t]);
        }
    }

    for (int t = 0; t < cnt; ++t) {
        float gate = bl::bf16_round(bl::warp_sum(acc_g[t]));
        float up   = bl::bf16_round(bl::warp_sum(acc_u[t]));
        if (lane == 0) {
            float act = bl::softcapf(gate, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gate)
                      * bl::softcapf(up, bl::UP_SOFTCAP);
            out[(int64_t)mks[t] * bl::INTER + i] = bl::to_bf16(act);
        }
    }
}

// ---- M == 1 fast path: moe_down NVFP4 (16 threads/row half-warp -> 16 rows/CTA, grid=(144, 8) = 1,152 CTAs) ----
__global__ void moe_down_nvfp4_m1_kernel(const __nv_bfloat16 *__restrict__ act,
                                         const int32_t *__restrict__ idx,
                                         const uint8_t *__restrict__ w2,
                                         const uint8_t *__restrict__ w2_scale,
                                         const float *__restrict__ w2_factor,
                                         __nv_bfloat16 *__restrict__ tmp_out) {
    int hwid = threadIdx.x >> 4; // 0..15
    int lane = threadIdx.x & 15; // 0..15
    int c = blockIdx.x * 16 + hwid;
    int mk = blockIdx.y;
    if (mk >= bl::TOP_K) return;

    __shared__ float act_s[bl::INTER];
    const __nv_bfloat16 *am = act + (int64_t)mk * bl::INTER;
    for (int j = threadIdx.x; j < bl::INTER; j += 256) {
        act_s[j] = __bfloat162float(__ldg(am + j));
    }
    __syncthreads();
    if (c >= bl::H) return;

    int e = idx[mk];
    constexpr int K_BYTES = bl::INTER / 2;   // 576
    constexpr int K_SCALES = bl::INTER / 16; // 72
    const uint64_t *wr = reinterpret_cast<const uint64_t *>(w2 + ((int64_t)e * bl::H + c) * K_BYTES);
    const uint8_t *sr = w2_scale + ((int64_t)e * bl::H + c) * K_SCALES;

    float dot = 0.0f;
    for (int blk = lane; blk < K_SCALES; blk += 16) {
        float sc = bl::fp8_e4m3_to_f32(__ldg(sr + blk));
        uint64_t bv = bl::ldcs_u64(wr + blk);
        const float2 *ap2 = reinterpret_cast<const float2 *>(act_s + blk * 16);
        float d = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float2 av = ap2[b];
            float2 f = bl::fp4x2_to_f32x2((uint32_t)(bv >> (b * 8)));
            d = fmaf(f.x, av.x, fmaf(f.y, av.y, d));
        }
        dot = fmaf(d, sc, dot);
    }
    float ev = bl::half_warp_sum(dot) * __ldg(w2_factor + e);
    if (lane == 0) tmp_out[(int64_t)mk * bl::H + c] = bl::to_bf16(ev);
}

// ---- M == 1 fast path: moe_down MXFP8 ----
__global__ void moe_down_mxfp8_m1_kernel(const __nv_bfloat16 *__restrict__ act,
                                         const int32_t *__restrict__ idx,
                                         const uint8_t *__restrict__ w2,
                                         const uint8_t *__restrict__ w2_scale,
                                         __nv_bfloat16 *__restrict__ tmp_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 8 + wid;
    int mk = blockIdx.y;
    if (mk >= bl::TOP_K) return;

    __shared__ float act_s[bl::INTER];
    const __nv_bfloat16 *am = act + (int64_t)mk * bl::INTER;
    for (int j = threadIdx.x; j < bl::INTER; j += 256) {
        act_s[j] = __bfloat162float(__ldg(am + j));
    }
    __syncthreads();
    if (c >= bl::H) return;

    int e = idx[mk];
    constexpr int K_SCALES = bl::INTER / 32; // 36
    const uint4 *wr4 = reinterpret_cast<const uint4 *>(w2 + ((int64_t)e * bl::H + c) * bl::INTER);
    const uint8_t *sr = w2_scale + ((int64_t)e * bl::H + c) * K_SCALES;
    float dot = 0.0f;
    for (int blk = lane; blk < K_SCALES; blk += 32) {
        float sc = bl::ue8m0_to_f32(__ldg(sr + blk));
        const float *ap = act_s + blk * 32;
        float d = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 pw = bl::ldcs_u4(wr4 + blk * 2 + h);
            uint32_t w32[4] = {pw.x, pw.y, pw.z, pw.w};
            const float *ah = ap + h * 16;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f0 = bl::fp8x2_to_f32x2(w32[q]);
                float2 f1 = bl::fp8x2_to_f32x2(w32[q] >> 16);
                d = fmaf(f0.x, ah[q * 4 + 0], fmaf(f0.y, ah[q * 4 + 1], d));
                d = fmaf(f1.x, ah[q * 4 + 2], fmaf(f1.y, ah[q * 4 + 3], d));
            }
        }
        dot = fmaf(d, sc, dot);
    }
    float ev = bl::warp_sum(dot);
    if (lane == 0) tmp_out[(int64_t)mk * bl::H + c] = bl::to_bf16(ev);
}

// ---- M > 1 Expert-Coalesced moe_down (NVFP4 half-warp 16 rows/CTA; MXFP8 warp 8 rows/CTA) ----
template <bool IS_MXFP8>
__global__ void moe_down_grouped_kernel(const __nv_bfloat16 *__restrict__ act,
                                        const int32_t *__restrict__ u_expert,
                                        const int32_t *__restrict__ u_count,
                                        const int32_t *__restrict__ u_mks,
                                        const int32_t *__restrict__ u_num,
                                        const uint8_t *__restrict__ w2,
                                        const uint8_t *__restrict__ w2_scale,
                                        const float *__restrict__ w2_factor,
                                        __nv_bfloat16 *__restrict__ tmp_out) {
    int u = blockIdx.y;
    if (u >= u_num[0]) return;

    int cnt = u_count[u];
    int e = u_expert[u];
    int mks[8];
    for (int t = 0; t < cnt; ++t) mks[t] = u_mks[u * 8 + t];

    // Load `cnt` BF16 intermediate activations into SMEM (<= 18 KB!)
    __shared__ __nv_bfloat16 act_s[8][bl::INTER];
    for (int t = 0; t < cnt; ++t) {
        const uint4 *src4 = reinterpret_cast<const uint4 *>(act + (int64_t)mks[t] * bl::INTER);
        uint4 *dst4 = reinterpret_cast<uint4 *>(act_s[t]);
        for (int blk = threadIdx.x; blk < bl::INTER / 8; blk += 256) {
            dst4[blk] = __ldg(src4 + blk);
        }
    }
    __syncthreads();

    if constexpr (!IS_MXFP8) {
        int hwid = threadIdx.x >> 4; // 0..15
        int lane = threadIdx.x & 15; // 0..15
        int c = blockIdx.x * 16 + hwid;
        if (c >= bl::H) return;

        constexpr int K_BYTES = bl::INTER / 2;   // 576
        constexpr int K_SCALES = bl::INTER / 16; // 72
        const uint64_t *wr = reinterpret_cast<const uint64_t *>(w2 + ((int64_t)e * bl::H + c) * K_BYTES);
        const uint8_t *sr = w2_scale + ((int64_t)e * bl::H + c) * K_SCALES;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = lane; blk < K_SCALES; blk += 16) {
            float sc = bl::fp8_e4m3_to_f32(__ldg(sr + blk));
            uint64_t bv = bl::ldcs_u64(wr + blk);
            float2 fw[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) fw[b] = bl::fp4x2_to_f32x2((uint32_t)(bv >> (b * 8)));

            int c0 = blk * 16;
            for (int t = 0; t < cnt; ++t) {
                const uint4 *ap = reinterpret_cast<const uint4 *>(act_s[t] + c0);
                uint4 a0 = ap[0], a1 = ap[1];
                const __nv_bfloat16 *ab0 = reinterpret_cast<const __nv_bfloat16 *>(&a0);
                const __nv_bfloat16 *ab1 = reinterpret_cast<const __nv_bfloat16 *>(&a1);
                float d = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    d = fmaf(fw[b].x, __bfloat162float(ab0[b * 2 + 0]),
                        fmaf(fw[b].y, __bfloat162float(ab0[b * 2 + 1]), d));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    d = fmaf(fw[4 + b].x, __bfloat162float(ab1[b * 2 + 0]),
                        fmaf(fw[4 + b].y, __bfloat162float(ab1[b * 2 + 1]), d));
                }
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
        float fac = __ldg(w2_factor + e);
        for (int t = 0; t < cnt; ++t) {
            float ev = bl::half_warp_sum(acc[t]) * fac;
            if (lane == 0) tmp_out[(int64_t)mks[t] * bl::H + c] = bl::to_bf16(ev);
        }
    } else {
        int wid = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int c = blockIdx.x * 8 + wid;
        if (c >= bl::H) return;

        constexpr int K_SCALES = bl::INTER / 32; // 36
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(w2 + ((int64_t)e * bl::H + c) * bl::INTER);
        const uint8_t *sr = w2_scale + ((int64_t)e * bl::H + c) * K_SCALES;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = lane; blk < K_SCALES; blk += 32) {
            float sc = bl::ue8m0_to_f32(__ldg(sr + blk));
            float dt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 pw = bl::ldcs_u4(wr4 + blk * 2 + h);
                uint32_t w32[4] = {pw.x, pw.y, pw.z, pw.w};
                float2 fw[8];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    fw[q * 2 + 0] = bl::fp8x2_to_f32x2(w32[q]);
                    fw[q * 2 + 1] = bl::fp8x2_to_f32x2(w32[q] >> 16);
                }
                int c0 = blk * 32 + h * 16;
                for (int t = 0; t < cnt; ++t) {
                    const uint4 *ap = reinterpret_cast<const uint4 *>(act_s[t] + c0);
                    uint4 a0 = ap[0], a1 = ap[1];
                    const __nv_bfloat16 *ab0 = reinterpret_cast<const __nv_bfloat16 *>(&a0);
                    const __nv_bfloat16 *ab1 = reinterpret_cast<const __nv_bfloat16 *>(&a1);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        dt[t] = fmaf(fw[b].x, __bfloat162float(ab0[b * 2 + 0]),
                                fmaf(fw[b].y, __bfloat162float(ab0[b * 2 + 1]), dt[t]));
                    }
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        dt[t] = fmaf(fw[4 + b].x, __bfloat162float(ab1[b * 2 + 0]),
                                fmaf(fw[4 + b].y, __bfloat162float(ab1[b * 2 + 1]), dt[t]));
                    }
                }
            }
            for (int t = 0; t < cnt; ++t) acc[t] = fmaf(dt[t], sc, acc[t]);
        }
        for (int t = 0; t < cnt; ++t) {
            float ev = bl::warp_sum(acc[t]);
            if (lane == 0) tmp_out[(int64_t)mks[t] * bl::H + c] = bl::to_bf16(ev);
        }
    }
}

// ---- moe_down Stage 2: Weighted top-8 reduction + 4-tap post-MLP sconv ----
__global__ void moe_down_reduce_sconv_kernel(const __nv_bfloat16 *__restrict__ tmp_in, int32_t M,
                                             const float *__restrict__ wts,
                                             const float *__restrict__ conv_w,
                                             float *__restrict__ conv_state,
                                             int32_t record_hist,
                                             float *__restrict__ out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= bl::H) return;

    float ext[11];
    ext[0] = conv_state[0 * bl::H + c];
    ext[1] = conv_state[1 * bl::H + c];
    ext[2] = conv_state[2 * bl::H + c];

    for (int m = 0; m < M; ++m) {
        float sum_e = 0.0f;
        #pragma unroll
        for (int k = 0; k < bl::TOP_K; ++k) {
            int mk = m * bl::TOP_K + k;
            sum_e = fmaf(wts[mk], __bfloat162float(tmp_in[(int64_t)mk * bl::H + c]), sum_e);
        }
        ext[3 + m] = bl::bf16_round(sum_e);
    }

    float cw0 = conv_w[c * 4 + 0];
    float cw1 = conv_w[c * 4 + 1];
    float cw2 = conv_w[c * 4 + 2];
    float cw3 = conv_w[c * 4 + 3];

    for (int m = 0; m < M; ++m) {
        float cv = cw0 * ext[m + 0] + cw1 * ext[m + 1] + cw2 * ext[m + 2] + cw3 * ext[m + 3];
        out[(int64_t)m * bl::H + c] = (cv + ext[m + 3]) * bl::INV_SQRT5;
    }
    conv_state[0 * bl::H + c] = ext[M + 0];
    conv_state[1 * bl::H + c] = ext[M + 1];
    conv_state[2 * bl::H + c] = ext[M + 2];
    if (record_hist) {
        for (int j = 0; j < 3 + M; ++j) conv_state[(3 + j) * bl::H + c] = ext[j];
    }
}

} // namespace

extern "C" {

int32_t bl_moe_up(uint64_t x_bf16, int32_t M,
                  uint64_t idx_i32,
                  uint64_t w13_data, uint64_t w13_scale, uint64_t w13_factor_f32,
                  int32_t fmt,
                  uint64_t out_act_bf16) {
    if (M <= 0 || M > 8 || (fmt != 0 && fmt != 1)) return -1;
    if (M == 1) {
        dim3 grid((bl::INTER + 7) / 8, bl::TOP_K);
        if (fmt == 0) {
            moe_up_nvfp4_m1_kernel<<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16),
                bl::as_t<const int32_t>(idx_i32),
                bl::as_t<const uint8_t>(w13_data),
                bl::as_t<const uint8_t>(w13_scale),
                bl::as_t<const float>(w13_factor_f32),
                bl::as_t<__nv_bfloat16>(out_act_bf16));
        } else {
            moe_up_mxfp8_m1_kernel<<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16),
                bl::as_t<const int32_t>(idx_i32),
                bl::as_t<const uint8_t>(w13_data),
                bl::as_t<const uint8_t>(w13_scale),
                bl::as_t<__nv_bfloat16>(out_act_bf16));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }

    if (!ensure_moe_scratch()) return -3;
    moe_bucket_kernel<<<1, bl::EXPERTS, 0, bl::g_stream>>>(
        bl::as_t<const int32_t>(idx_i32), M,
        g_u_expert, g_u_count, g_u_mks, g_u_num);
    dim3 grid((bl::INTER + 7) / 8, M * bl::TOP_K);
    if (fmt == 0) {
        moe_up_nvfp4_grouped_kernel<<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16),
            g_u_expert, g_u_count, g_u_mks, g_u_num,
            bl::as_t<const uint8_t>(w13_data),
            bl::as_t<const uint8_t>(w13_scale),
            bl::as_t<const float>(w13_factor_f32),
            bl::as_t<__nv_bfloat16>(out_act_bf16));
    } else {
        moe_up_mxfp8_grouped_kernel<<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16),
            g_u_expert, g_u_count, g_u_mks, g_u_num,
            bl::as_t<const uint8_t>(w13_data),
            bl::as_t<const uint8_t>(w13_scale),
            bl::as_t<__nv_bfloat16>(out_act_bf16));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_moe_down(uint64_t act_bf16, int32_t M,
                    uint64_t idx_i32, uint64_t wts_f32,
                    uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32,
                    int32_t fmt,
                    uint64_t conv_w_f32, uint64_t conv_state_f32,
                    uint64_t out_f32) {
    if (M <= 0 || M > 8 || (fmt != 0 && fmt != 1)) return -1;
    if (!ensure_moe_scratch()) return -3;

    if (M == 1) {
        if (fmt == 0) {
            dim3 grid((bl::H + 15) / 16, bl::TOP_K);
            moe_down_nvfp4_m1_kernel<<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                bl::as_t<const int32_t>(idx_i32),
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                bl::as_t<const float>(w2_factor_f32),
                g_moe_down_tmp);
        } else {
            dim3 grid((bl::H + 7) / 8, bl::TOP_K);
            moe_down_mxfp8_m1_kernel<<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                bl::as_t<const int32_t>(idx_i32),
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                g_moe_down_tmp);
        }
    } else {
        moe_bucket_kernel<<<1, bl::EXPERTS, 0, bl::g_stream>>>(
            bl::as_t<const int32_t>(idx_i32), M,
            g_u_expert, g_u_count, g_u_mks, g_u_num);
        if (fmt == 0) {
            dim3 grid((bl::H + 15) / 16, M * bl::TOP_K);
            moe_down_grouped_kernel<false><<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                g_u_expert, g_u_count, g_u_mks, g_u_num,
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                bl::as_t<const float>(w2_factor_f32),
                g_moe_down_tmp);
        } else {
            dim3 grid((bl::H + 7) / 8, M * bl::TOP_K);
            moe_down_grouped_kernel<true><<<grid, 256, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                g_u_expert, g_u_count, g_u_mks, g_u_num,
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                nullptr,
                g_moe_down_tmp);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return -2;

    moe_down_reduce_sconv_kernel<<<(bl::H + 255) / 256, 256, 0, bl::g_stream>>>(
        g_moe_down_tmp, M,
        bl::as_t<const float>(wts_f32),
        bl::as_t<const float>(conv_w_f32),
        bl::as_t<float>(conv_state_f32),
        bl::g_spec_record,
        bl::as_t<float>(out_f32));
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

} // extern "C"
