#include "bl_api.h"
#include "bl_common.cuh"

// Blackwell sm_120a CUDA kernels for Inkling-2-Mini-DFlash2 parallel block-8 diffusion drafter:
//   - H=2304, 5 layers, 32 Q heads, 8 KV heads, head_dim=128, inter=6912
//   - Sliding window=2048 (ring cap 2048), is_causal=false within block, RoPE theta=10000 (NeoX)
//   - Dynamic grouped 2-tap convolutions (group_size=16, 144 groups) before & after attn/MLP
//   - Exact 2-stage top-16 + rank-256 Markov candidate selector with post-correction softcap(30.0)
//   - 100% CUDA-Graph capturable!

namespace {

constexpr int DF_H = 2304;
constexpr int DF_Q_HEADS = 32;
constexpr int DF_KV_HEADS = 8;
constexpr int DF_HEAD_DIM = 128;
constexpr int DF_Q_DIM = DF_Q_HEADS * DF_HEAD_DIM;    // 4096
constexpr int DF_KV_DIM = DF_KV_HEADS * DF_HEAD_DIM;  // 1024
constexpr int DF_QKV_DIM = DF_Q_DIM + 2 * DF_KV_DIM;  // 6144
constexpr int DF_CONV_G = 144;                        // 2304 / 16
constexpr int DF_CONV_PROJ = 576;                     // 2 * 2 * 144
constexpr int DF_RING = 2048;
constexpr int DF_RING_MASK = DF_RING - 1;
constexpr int DF_RANK = 256;
constexpr int DF_TOPK = 16;
constexpr int DF_TOPK_TILES = 64;
constexpr float DF_ROPE_THETA = 10000.0f;

// Persistent workspace for 2-stage topk16: [8, 64, 16] pairs (score f32 + id i32) = 64 KB
static float *g_topk_tile_vals = nullptr;
static int32_t *g_topk_tile_ids = nullptr;

static bool ensure_df_scratch() {
    if (!g_topk_tile_vals) {
        size_t n = (size_t)8 * DF_TOPK_TILES * DF_TOPK;
        if (cudaMalloc(&g_topk_tile_vals, n * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_topk_tile_ids, n * sizeof(int32_t)) != cudaSuccess) return false;
    }
    return true;
}

// ---- 1. Batched Linear via Blackwell m16n8k16 Tensor Core MMA (K % 128 == 0, M <= 8, BF16/FP8) ----
// 8 warps/CTA (256 threads): strided across 128-col chunks so ANY K multiple of 128 (2304, 4096, 6912, 9216) works!
template <bool IS_FP8>
__global__ void __launch_bounds__(8 * 32)
df_linear_mma_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M, int32_t K,
                     const void *__restrict__ w_data, const float *__restrict__ w_scale,
                     int32_t N, __nv_bfloat16 *__restrict__ out_bf16,
                     float *__restrict__ out_f32) {
    // Grid y covers independent eight-token tiles of a prompt. Keep the
    // same warp assignment and accumulation order as a single draft block.
    int first = blockIdx.y * 8;
    x += (int64_t)first * K;
    if (out_bf16) out_bf16 += (int64_t)first * N;
    if (out_f32) out_f32 += (int64_t)first * N;
    M -= first;
    int r0 = blockIdx.x * 16;
    if (r0 >= N) return;
    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int ra = r0 + g, rb = r0 + 8 + g;
    bool va = ra < N, vb = rb < N;
    uint64_t pol = bl::l2_evict_first();
    int row_bytes = IS_FP8 ? K : (K * 2);
    const uint8_t *wa = static_cast<const uint8_t *>(w_data) + (int64_t)(va ? ra : 0) * row_bytes;
    const uint8_t *wb = static_cast<const uint8_t *>(w_data) + (int64_t)(vb ? rb : 0) * row_bytes;

    int num_128 = K / 128;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk128 = warp; blk128 < num_128; blk128 += 8) {
        int c = blk128 * 4 + t; // 32-col chunk
        uint32_t a[16], b[16];
        if constexpr (IS_FP8) {
            uint4 pa0 = va ? bl::ld_stream256(wa + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 pa1 = va ? bl::ld_stream256(wa + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint4 pb0 = vb ? bl::ld_stream256(wb + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 pb1 = vb ? bl::ld_stream256(wb + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint32_t wa8[8] = {pa0.x, pa0.y, pa0.z, pa0.w, pa1.x, pa1.y, pa1.z, pa1.w};
            uint32_t wb8[8] = {pb0.x, pb0.y, pb0.z, pb0.w, pb1.x, pb1.y, pb1.z, pb1.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[2*k+0] = bl::e4m3x2_to_bf16x2(wa8[k]);
                a[2*k+1] = bl::e4m3x2_to_bf16x2(wa8[k] >> 16);
                b[2*k+0] = bl::e4m3x2_to_bf16x2(wb8[k]);
                b[2*k+1] = bl::e4m3x2_to_bf16x2(wb8[k] >> 16);
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 qa = va ? bl::ld_stream256(wa + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                uint4 qb = vb ? bl::ld_stream256(wb + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                a[4*v+0] = qa.x; a[4*v+1] = qa.y; a[4*v+2] = qa.z; a[4*v+3] = qa.w;
                b[4*v+0] = qb.x; b[4*v+1] = qb.y; b[4*v+2] = qb.z; b[4*v+3] = qb.w;
            }
        }
        uint32_t xv[16];
        if (g < M) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)g * K + c * 32);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 q = __ldg(xp + v);
                xv[4*v+0] = q.x; xv[4*v+1] = q.y; xv[4*v+2] = q.z; xv[4*v+3] = q.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bl::mma_bf16_m16n8k16(d, a[2*i], b[2*i], a[2*i+1], b[2*i+1], xv[2*i], xv[2*i+1]);
        }
    }

    __shared__ float red[8][16][8];
    red[warp][g][2 * t + 0]     = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t + 0] = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        int ri = threadIdx.x >> 3;
        int m = threadIdx.x & 7;
        int row = r0 + ri;
        if (m < M && row < N) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += red[w][ri][m];
            if constexpr (IS_FP8) s *= __ldg(w_scale + row);
            if (out_bf16) out_bf16[(int64_t)m * N + row] = bl::to_bf16(s);
            if (out_f32)  out_f32[(int64_t)m * N + row] = s;
        }
    }
}

// ---- 2. Fused Gate + Up + SiLU*Mul via Blackwell m16n8k16 Tensor Core MMA ----
template <bool IS_FP8>
__global__ void __launch_bounds__(6 * 32)
df_swiglu_mma_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M, int32_t K,
                     const void *__restrict__ wg_data, const float *__restrict__ wg_scale,
                     const void *__restrict__ wu_data, const float *__restrict__ wu_scale,
                     int32_t N, __nv_bfloat16 *__restrict__ out_bf16) {
    int r0 = blockIdx.x * 16;
    if (r0 >= N) return;
    int warp = threadIdx.x >> 5; // 0..5
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int ra = r0 + g, rb = r0 + 8 + g;
    bool va = ra < N, vb = rb < N;
    uint64_t pol = bl::l2_evict_first();
    int row_bytes = IS_FP8 ? K : (K * 2);
    const uint8_t *wga = static_cast<const uint8_t *>(wg_data) + (int64_t)(va ? ra : 0) * row_bytes;
    const uint8_t *wgb = static_cast<const uint8_t *>(wg_data) + (int64_t)(vb ? rb : 0) * row_bytes;
    const uint8_t *wua = static_cast<const uint8_t *>(wu_data) + (int64_t)(va ? ra : 0) * row_bytes;
    const uint8_t *wub = static_cast<const uint8_t *>(wu_data) + (int64_t)(vb ? rb : 0) * row_bytes;

    int num_128 = K / 128;
    float dg[4] = {0, 0, 0, 0}, du[4] = {0, 0, 0, 0};
    for (int blk128 = warp; blk128 < num_128; blk128 += 6) {
        int c = blk128 * 4 + t;
        uint32_t xv[16];
        if (g < M) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)g * K + c * 32);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 q = __ldg(xp + v);
                xv[4*v+0] = q.x; xv[4*v+1] = q.y; xv[4*v+2] = q.z; xv[4*v+3] = q.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0;
        }

        uint32_t ag[16], bg[16], au[16], bu[16];
        if constexpr (IS_FP8) {
            uint4 ga0 = va ? bl::ld_stream256(wga + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 ga1 = va ? bl::ld_stream256(wga + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint4 gb0 = vb ? bl::ld_stream256(wgb + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 gb1 = vb ? bl::ld_stream256(wgb + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint4 ua0 = va ? bl::ld_stream256(wua + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 ua1 = va ? bl::ld_stream256(wua + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint4 ub0 = vb ? bl::ld_stream256(wub + c * 32, pol)      : make_uint4(0,0,0,0);
            uint4 ub1 = vb ? bl::ld_stream256(wub + c * 32 + 16, pol) : make_uint4(0,0,0,0);
            uint32_t g8a[8] = {ga0.x, ga0.y, ga0.z, ga0.w, ga1.x, ga1.y, ga1.z, ga1.w};
            uint32_t g8b[8] = {gb0.x, gb0.y, gb0.z, gb0.w, gb1.x, gb1.y, gb1.z, gb1.w};
            uint32_t u8a[8] = {ua0.x, ua0.y, ua0.z, ua0.w, ua1.x, ua1.y, ua1.z, ua1.w};
            uint32_t u8b[8] = {ub0.x, ub0.y, ub0.z, ub0.w, ub1.x, ub1.y, ub1.z, ub1.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ag[2*k+0] = bl::e4m3x2_to_bf16x2(g8a[k]); ag[2*k+1] = bl::e4m3x2_to_bf16x2(g8a[k] >> 16);
                bg[2*k+0] = bl::e4m3x2_to_bf16x2(g8b[k]); bg[2*k+1] = bl::e4m3x2_to_bf16x2(g8b[k] >> 16);
                au[2*k+0] = bl::e4m3x2_to_bf16x2(u8a[k]); au[2*k+1] = bl::e4m3x2_to_bf16x2(u8a[k] >> 16);
                bu[2*k+0] = bl::e4m3x2_to_bf16x2(u8b[k]); bu[2*k+1] = bl::e4m3x2_to_bf16x2(u8b[k] >> 16);
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 qga = va ? bl::ld_stream256(wga + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                uint4 qgb = vb ? bl::ld_stream256(wgb + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                uint4 qua = va ? bl::ld_stream256(wua + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                uint4 qub = vb ? bl::ld_stream256(wub + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                ag[4*v+0] = qga.x; ag[4*v+1] = qga.y; ag[4*v+2] = qga.z; ag[4*v+3] = qga.w;
                bg[4*v+0] = qgb.x; bg[4*v+1] = qgb.y; bg[4*v+2] = qgb.z; bg[4*v+3] = qgb.w;
                au[4*v+0] = qua.x; au[4*v+1] = qua.y; au[4*v+2] = qua.z; au[4*v+3] = qua.w;
                bu[4*v+0] = qub.x; bu[4*v+1] = qub.y; bu[4*v+2] = qub.z; bu[4*v+3] = qub.w;
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bl::mma_bf16_m16n8k16(dg, ag[2*i], bg[2*i], ag[2*i+1], bg[2*i+1], xv[2*i], xv[2*i+1]);
            bl::mma_bf16_m16n8k16(du, au[2*i], bu[2*i], au[2*i+1], bu[2*i+1], xv[2*i], xv[2*i+1]);
        }
    }

    __shared__ float red_g[6][16][8];
    __shared__ float red_u[6][16][8];
    red_g[warp][g][2*t+0] = dg[0]; red_g[warp][g][2*t+1] = dg[1];
    red_g[warp][g+8][2*t+0] = dg[2]; red_g[warp][g+8][2*t+1] = dg[3];
    red_u[warp][g][2*t+0] = du[0]; red_u[warp][g][2*t+1] = du[1];
    red_u[warp][g+8][2*t+0] = du[2]; red_u[warp][g+8][2*t+1] = du[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        int ri = threadIdx.x >> 3;
        int m = threadIdx.x & 7;
        int row = r0 + ri;
        if (m < M && row < N) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int w = 0; w < 6; ++w) { sg += red_g[w][ri][m]; su += red_u[w][ri][m]; }
            if constexpr (IS_FP8) {
                sg *= __ldg(wg_scale + row);
                su *= __ldg(wu_scale + row);
            }
            float gv = bl::bf16_round(sg);
            float uv = bl::bf16_round(su);
            out_bf16[(int64_t)m * N + row] = bl::to_bf16((gv * bl::sigmoidf_exact(gv)) * uv);
        }
    }
}

// Fallback scalar GEMV for any K not divisible by 128
template <bool IS_FP8>
__global__ void df_linear_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M, int32_t K,
                                 const void *__restrict__ w_data, const float *__restrict__ w_scale,
                                 int32_t N, __nv_bfloat16 *__restrict__ out_bf16,
                                 float *__restrict__ out_f32) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if constexpr (IS_FP8) {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const uint8_t *>(w_data) + (int64_t)row * K);
        int chunks = K / 16;
        for (int blk = lane; blk < chunks; blk += 32) {
            uint4 packed = bl::ldcs_u4(wr4 + blk);
            uint32_t ws[4] = {packed.x, packed.y, packed.z, packed.w};
            float2 wf[8];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wf[u * 2 + 0] = bl::fp8x2_to_f32x2(ws[u]);
                wf[u * 2 + 1] = bl::fp8x2_to_f32x2(ws[u] >> 16);
            }
            int c0 = blk * 16;
            for (int m = 0; m < M; ++m) {
                const uint4 *xr = reinterpret_cast<const uint4 *>(x + (int64_t)m * K + c0);
                uint4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
                const __nv_bfloat16 *xb0 = reinterpret_cast<const __nv_bfloat16 *>(&x0);
                const __nv_bfloat16 *xb1 = reinterpret_cast<const __nv_bfloat16 *>(&x1);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = fmaf(wf[j].x, __bfloat162float(xb0[j * 2 + 0]),
                        fmaf(wf[j].y, __bfloat162float(xb0[j * 2 + 1]), s));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = fmaf(wf[4 + j].x, __bfloat162float(xb1[j * 2 + 0]),
                        fmaf(wf[4 + j].y, __bfloat162float(xb1[j * 2 + 1]), s));
                }
                acc[m] += s;
            }
        }
        float scale = __ldg(w_scale + row);
        for (int m = 0; m < M; ++m) {
            float v = bl::warp_sum(acc[m]) * scale;
            if (lane == 0) {
                if (out_bf16) out_bf16[(int64_t)m * N + row] = bl::to_bf16(v);
                if (out_f32)  out_f32[(int64_t)m * N + row] = v;
            }
        }
    } else {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const __nv_bfloat16 *>(w_data) + (int64_t)row * K);
        int chunks = K / 8;
        for (int blk = lane; blk < chunks; blk += 32) {
            uint4 wp = bl::ldcs_u4(wr4 + blk);
            const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
            int c0 = blk * 8;
            for (int m = 0; m < M; ++m) {
                uint4 xp = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * K + c0));
                const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], __bfloat162float(xb[j]), s);
                acc[m] += s;
            }
        }
        for (int m = 0; m < M; ++m) {
            float v = bl::warp_sum(acc[m]);
            if (lane == 0) {
                if (out_bf16) out_bf16[(int64_t)m * N + row] = bl::to_bf16(v);
                if (out_f32)  out_f32[(int64_t)m * N + row] = v;
            }
        }
    }
}

// ---- 2. Fused Gate + Up + SiLU*Mul (reads x once, zero [M, 13824] roundtrip!) ----
template <bool IS_FP8>
__global__ void df_swiglu_linear_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M, int32_t K,
                                        const void *__restrict__ wg_data, const float *__restrict__ wg_scale,
                                        const void *__restrict__ wu_data, const float *__restrict__ wu_scale,
                                        int32_t N, __nv_bfloat16 *__restrict__ out_bf16) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if constexpr (IS_FP8) {
        const uint4 *wg4 = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(wg_data) + (int64_t)row * K);
        const uint4 *wu4 = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(wu_data) + (int64_t)row * K);
        int chunks = K / 16;
        for (int blk = lane; blk < chunks; blk += 32) {
            uint4 pg = bl::ldcs_u4(wg4 + blk);
            uint4 pu = bl::ldcs_u4(wu4 + blk);
            uint32_t g32[4] = {pg.x, pg.y, pg.z, pg.w};
            uint32_t u32[4] = {pu.x, pu.y, pu.z, pu.w};
            float2 fg[8], fu[8];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                fg[u * 2 + 0] = bl::fp8x2_to_f32x2(g32[u]);
                fg[u * 2 + 1] = bl::fp8x2_to_f32x2(g32[u] >> 16);
                fu[u * 2 + 0] = bl::fp8x2_to_f32x2(u32[u]);
                fu[u * 2 + 1] = bl::fp8x2_to_f32x2(u32[u] >> 16);
            }
            int c0 = blk * 16;
            for (int m = 0; m < M; ++m) {
                const uint4 *xr = reinterpret_cast<const uint4 *>(x + (int64_t)m * K + c0);
                uint4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
                const __nv_bfloat16 *xb0 = reinterpret_cast<const __nv_bfloat16 *>(&x0);
                const __nv_bfloat16 *xb1 = reinterpret_cast<const __nv_bfloat16 *>(&x1);
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0 = __bfloat162float(xb0[j * 2 + 0]);
                    float v1 = __bfloat162float(xb0[j * 2 + 1]);
                    sg = fmaf(fg[j].x, v0, fmaf(fg[j].y, v1, sg));
                    su = fmaf(fu[j].x, v0, fmaf(fu[j].y, v1, su));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0 = __bfloat162float(xb1[j * 2 + 0]);
                    float v1 = __bfloat162float(xb1[j * 2 + 1]);
                    sg = fmaf(fg[4 + j].x, v0, fmaf(fg[4 + j].y, v1, sg));
                    su = fmaf(fu[4 + j].x, v0, fmaf(fu[4 + j].y, v1, su));
                }
                ag[m] += sg;
                au[m] += su;
            }
        }
        float scg = __ldg(wg_scale + row);
        float scu = __ldg(wu_scale + row);
        for (int m = 0; m < M; ++m) {
            float g = bl::bf16_round(bl::warp_sum(ag[m]) * scg);
            float u = bl::bf16_round(bl::warp_sum(au[m]) * scu);
            if (lane == 0) {
                float act = (g * bl::sigmoidf_exact(g)) * u;
                out_bf16[(int64_t)m * N + row] = bl::to_bf16(act);
            }
        }
    } else {
        const uint4 *wg4 = reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(wg_data) + (int64_t)row * K);
        const uint4 *wu4 = reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(wu_data) + (int64_t)row * K);
        int chunks = K / 8;
        for (int blk = lane; blk < chunks; blk += 32) {
            uint4 pg = bl::ldcs_u4(wg4 + blk);
            uint4 pu = bl::ldcs_u4(wu4 + blk);
            const __nv_bfloat16 *wgb = reinterpret_cast<const __nv_bfloat16 *>(&pg);
            const __nv_bfloat16 *wub = reinterpret_cast<const __nv_bfloat16 *>(&pu);
            float fg[8], fu[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                fg[j] = __bfloat162float(wgb[j]);
                fu[j] = __bfloat162float(wub[j]);
            }
            int c0 = blk * 8;
            for (int m = 0; m < M; ++m) {
                uint4 xp = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * K + c0));
                const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float xv = __bfloat162float(xb[j]);
                    sg = fmaf(fg[j], xv, sg);
                    su = fmaf(fu[j], xv, su);
                }
                ag[m] += sg;
                au[m] += su;
            }
        }
        for (int m = 0; m < M; ++m) {
            float g = bl::bf16_round(bl::warp_sum(ag[m]));
            float u = bl::bf16_round(bl::warp_sum(au[m]));
            if (lane == 0) {
                float act = (g * bl::sigmoidf_exact(g)) * u;
                out_bf16[(int64_t)m * N + row] = bl::to_bf16(act);
            }
        }
    }
}

// ---- 3. Plain BF16 RMSNorm ----
__global__ void df_rmsnorm_kernel(const __nv_bfloat16 *__restrict__ x,
                                  const __nv_bfloat16 *__restrict__ w,
                                  int32_t M, int32_t H, __nv_bfloat16 *__restrict__ out) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16 *xr = x + (int64_t)m * H;
    __nv_bfloat16 *dst = out + (int64_t)m * H;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = __bfloat162float(xr[i]);
        sq += v * v;
    }
    float inv = rsqrtf(bl::block_sum<256>(sq) / (float)H + bl::EPS);
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        dst[i] = bl::to_bf16(v);
    }
}

// Helper: NeoX 1D RoPE pair (j in 0..63, head_dim = 128, theta = 10000.0)
__device__ __forceinline__ void neox_rope_pair(int j, int64_t pos, float x0, float x1,
                                               float &y0, float &y1) {
    float inv_freq = powf(DF_ROPE_THETA, -2.0f * (float)j / (float)DF_HEAD_DIM);
    float angle = (float)pos * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);
    y0 = x0 * c - x1 * s;
    y1 = x1 * c + x0 * s;
}

// ---- 4. Context KV ring write: K per-head RMSNorm + NeoX RoPE(pos0+t), V copy ----
// Grid: (DF_KV_HEADS = 8, n_toks), Block: 64 threads (each thread owns pair (j, j+64))
__global__ void df_ctx_kv_write_kernel(const __nv_bfloat16 *__restrict__ kv_raw,
                                       const __nv_bfloat16 *__restrict__ k_norm_w,
                                       int64_t pos0, int32_t n_toks,
                                       __nv_bfloat16 *__restrict__ k_ring,
                                       __nv_bfloat16 *__restrict__ v_ring) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int j = threadIdx.x; // 0..63
    if (kvh >= DF_KV_HEADS || t >= n_toks || j >= 64) return;

    const __nv_bfloat16 *row = kv_raw + (int64_t)t * (2 * DF_KV_DIM);
    const __nv_bfloat16 *kr = row + kvh * DF_HEAD_DIM;
    const __nv_bfloat16 *vr = row + DF_KV_DIM + kvh * DF_HEAD_DIM;

    float k0 = __bfloat162float(kr[j]);
    float k1 = __bfloat162float(kr[j + 64]);
    float sq = k0 * k0 + k1 * k1;

    // 64-thread (2-warp) sum
    float ws = bl::warp_sum(sq);
    __shared__ float sm[2];
    if ((j & 31) == 0) sm[j >> 5] = ws;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / (float)DF_HEAD_DIM) + bl::EPS);

    float nk0 = bl::bf16_round(k0 * inv_rms * __bfloat162float(k_norm_w[j]));
    float nk1 = bl::bf16_round(k1 * inv_rms * __bfloat162float(k_norm_w[j + 64]));

    int64_t pos = pos0 + t;
    float rk0, rk1;
    neox_rope_pair(j, pos, nk0, nk1, rk0, rk1);

    int64_t slot = pos & DF_RING_MASK;
    int64_t dst_off = slot * DF_KV_DIM + kvh * DF_HEAD_DIM;
    k_ring[dst_off + j]      = bl::to_bf16(rk0);
    k_ring[dst_off + j + 64] = bl::to_bf16(rk1);
    v_ring[dst_off + j]      = vr[j];
    v_ring[dst_off + j + 64] = vr[j + 64];
}

// ---- 5. Block Embed [anchor, mask, ..., mask] + layer-0 input_layernorm ----
__global__ void df_embed_block_kernel(const __nv_bfloat16 *__restrict__ embed,
                                      const float *__restrict__ embed_norm,
                                      int32_t use_embed_norm,
                                      const int64_t *__restrict__ anchor_dev,
                                      int64_t mask_tok,
                                      const __nv_bfloat16 *__restrict__ ln0_w,
                                      int32_t B,
                                      __nv_bfloat16 *__restrict__ x_out,
                                      __nv_bfloat16 *__restrict__ norm0_out) {
    int b = blockIdx.x;
    if (b >= B) return;
    int64_t tok = (b == 0) ? anchor_dev[0] : mask_tok;
    const __nv_bfloat16 *erow = embed + tok * DF_H;

    constexpr int ELEMS = DF_H / 256; // 9
    float ev[ELEMS];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        float v = __bfloat162float(erow[c]);
        ev[k] = v;
        sq += v * v;
    }

    if (use_embed_norm && embed_norm) {
        float inv_e = rsqrtf(bl::block_sum<256>(sq) * (1.0f / (float)DF_H) + bl::EPS);
        sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            int c = threadIdx.x + k * 256;
            float v = bl::bf16_round(ev[k] * inv_e * embed_norm[c]);
            ev[k] = v;
            sq += v * v;
        }
    }

    float inv_ln = rsqrtf(bl::block_sum<256>(sq) * (1.0f / (float)DF_H) + bl::EPS);
    int64_t row_off = (int64_t)b * DF_H;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        x_out[row_off + c] = bl::to_bf16(ev[k]);
        norm0_out[row_off + c] = bl::to_bf16(ev[k] * inv_ln * __bfloat162float(ln0_w[c]));
    }
}

// ---- 6. Side-0 Dynamic Grouped 2-Tap Convolution (prepare) ----
__global__ void df_conv_prepare_kernel(const __nv_bfloat16 *__restrict__ x,
                                       const __nv_bfloat16 *__restrict__ proj,
                                       const __nv_bfloat16 *__restrict__ base_kernel,
                                       int32_t B,
                                       __nv_bfloat16 *__restrict__ y_out) {
    int t = blockIdx.x;
    if (t >= B) return;
    for (int c = threadIdx.x; c < DF_H; c += 256) {
        int g = c >> 4; // group_size = 16
        float w0 = __bfloat162float(base_kernel[0 * DF_H + c])
                 + __bfloat162float(proj[(int64_t)t * DF_CONV_PROJ + 0 * DF_CONV_G + g]);
        float acc = w0 * __bfloat162float(x[(int64_t)t * DF_H + c]);
        if (t >= 1) {
            float w1 = __bfloat162float(base_kernel[1 * DF_H + c])
                     + __bfloat162float(proj[(int64_t)t * DF_CONV_PROJ + 1 * DF_CONV_G + g]);
            acc = fmaf(w1, __bfloat162float(x[(int64_t)(t - 1) * DF_H + c]), acc);
        }
        y_out[(int64_t)t * DF_H + c] = bl::to_bf16(acc);
    }
}

// ---- 7. Side-1 Dynamic Grouped 2-Tap Conv + Residual Add + RMSNorm ----
__global__ void df_conv_finish_add_rmsnorm_kernel(const __nv_bfloat16 *__restrict__ sub,
                                                  const __nv_bfloat16 *__restrict__ proj,
                                                  const __nv_bfloat16 *__restrict__ base_kernel,
                                                  __nv_bfloat16 *__restrict__ res_inout,
                                                  const __nv_bfloat16 *__restrict__ norm_w,
                                                  int32_t B, int32_t norm_start_row,
                                                  __nv_bfloat16 *__restrict__ norm_out) {
    int t = blockIdx.x;
    if (t >= B) return;
    constexpr int ELEMS = DF_H / 256; // 9
    float rnew[ELEMS];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        int g = c >> 4;
        float w0 = __bfloat162float(base_kernel[2 * DF_H + c])
                 + __bfloat162float(proj[(int64_t)t * DF_CONV_PROJ + 2 * DF_CONV_G + g]);
        float acc = w0 * __bfloat162float(sub[(int64_t)t * DF_H + c]);
        if (t >= 1) {
            float w1 = __bfloat162float(base_kernel[3 * DF_H + c])
                     + __bfloat162float(proj[(int64_t)t * DF_CONV_PROJ + 3 * DF_CONV_G + g]);
            acc = fmaf(w1, __bfloat162float(sub[(int64_t)(t - 1) * DF_H + c]), acc);
        }
        float sum = bl::bf16_round(bl::bf16_round(acc) + __bfloat162float(res_inout[(int64_t)t * DF_H + c]));
        res_inout[(int64_t)t * DF_H + c] = bl::to_bf16(sum);
        rnew[k] = sum;
        sq += sum * sum;
    }
    if (t >= norm_start_row) {
        float inv = rsqrtf(bl::block_sum<256>(sq) * (1.0f / (float)DF_H) + bl::EPS);
        int out_row = t - norm_start_row;
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            int c = threadIdx.x + k * 256;
            norm_out[(int64_t)out_row * DF_H + c] = bl::to_bf16(rnew[k] * inv * __bfloat162float(norm_w[c]));
        }
    }
}

// ---- 8. Block Q/K per-head RMSNorm + NeoX RoPE(frontier + t) + V split ----
// Grid: (DF_Q_HEADS + DF_KV_HEADS = 40, B), Block: 64 threads (pairs j, j+64)
__global__ void df_qk_norm_rope_kernel(const __nv_bfloat16 *__restrict__ qkv,
                                       const __nv_bfloat16 *__restrict__ q_norm_w,
                                       const __nv_bfloat16 *__restrict__ k_norm_w,
                                       const int64_t *__restrict__ frontier_dev,
                                       int32_t B,
                                       __nv_bfloat16 *__restrict__ q_out,
                                       __nv_bfloat16 *__restrict__ k_out,
                                       __nv_bfloat16 *__restrict__ v_out) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int j = threadIdx.x; // 0..63
    if (t >= B || j >= 64) return;

    int64_t pos = frontier_dev[0] + t;
    const __nv_bfloat16 *row = qkv + (int64_t)t * DF_QKV_DIM;

    __shared__ float sm[2];
    if (h < DF_Q_HEADS) {
        const __nv_bfloat16 *qr = row + h * DF_HEAD_DIM;
        float x0 = __bfloat162float(qr[j]);
        float x1 = __bfloat162float(qr[j + 64]);
        float ws = bl::warp_sum(x0 * x0 + x1 * x1);
        if ((j & 31) == 0) sm[j >> 5] = ws;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / (float)DF_HEAD_DIM) + bl::EPS);
        float n0 = bl::bf16_round(x0 * inv * __bfloat162float(q_norm_w[j]));
        float n1 = bl::bf16_round(x1 * inv * __bfloat162float(q_norm_w[j + 64]));
        float r0, r1;
        neox_rope_pair(j, pos, n0, n1, r0, r1);
        __nv_bfloat16 *dst = q_out + ((int64_t)t * DF_Q_HEADS + h) * DF_HEAD_DIM;
        dst[j]      = bl::to_bf16(r0);
        dst[j + 64] = bl::to_bf16(r1);
    } else {
        int kvh = h - DF_Q_HEADS;
        const __nv_bfloat16 *kr = row + DF_Q_DIM + kvh * DF_HEAD_DIM;
        const __nv_bfloat16 *vr = row + DF_Q_DIM + DF_KV_DIM + kvh * DF_HEAD_DIM;
        float x0 = __bfloat162float(kr[j]);
        float x1 = __bfloat162float(kr[j + 64]);
        float ws = bl::warp_sum(x0 * x0 + x1 * x1);
        if ((j & 31) == 0) sm[j >> 5] = ws;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / (float)DF_HEAD_DIM) + bl::EPS);
        float n0 = bl::bf16_round(x0 * inv * __bfloat162float(k_norm_w[j]));
        float n1 = bl::bf16_round(x1 * inv * __bfloat162float(k_norm_w[j + 64]));
        float r0, r1;
        neox_rope_pair(j, pos, n0, n1, r0, r1);
        __nv_bfloat16 *kd = k_out + ((int64_t)t * DF_KV_HEADS + kvh) * DF_HEAD_DIM;
        __nv_bfloat16 *vd = v_out + ((int64_t)t * DF_KV_HEADS + kvh) * DF_HEAD_DIM;
        kd[j]      = bl::to_bf16(r0);
        kd[j + 64] = bl::to_bf16(r1);
        vd[j]      = vr[j];
        vd[j + 64] = vr[j + 64];
    }
}

// ---- 9. 4-Warp Multi-Key Sliding-Window GQA Attention (32 Q heads, 8 KV heads, window=2048) ----
// Grid: (DF_Q_HEADS = 32, B = 8) = 256 CTAs x 4 warps = 1,024 warps! 4x faster at long context!
__global__ void df_swa_attn_kernel(const __nv_bfloat16 *__restrict__ q,
                                   const __nv_bfloat16 *__restrict__ k_blk,
                                   const __nv_bfloat16 *__restrict__ v_blk,
                                   const __nv_bfloat16 *__restrict__ k_ring,
                                   const __nv_bfloat16 *__restrict__ v_ring,
                                   const int64_t *__restrict__ frontier_dev,
                                   int32_t B, int32_t is_causal,
                                   __nv_bfloat16 *__restrict__ out) {
    int qh = blockIdx.x;
    int qi = blockIdx.y;
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31, owns dims [lane*4 .. lane*4+3]
    if (qh >= DF_Q_HEADS || qi >= B) return;

    int64_t frontier = frontier_dev[0];
    int64_t pq = frontier + qi;
    int64_t lo = pq - (DF_RING - 1);
    if (lo < 0) lo = 0;
    int64_t hi = is_causal ? pq : (frontier + B - 1);

    int d0 = lane * 4;
    const __nv_bfloat16 *qp = q + ((int64_t)qi * DF_Q_HEADS + qh) * DF_HEAD_DIM + d0;
    uint2 qpack = __ldg(reinterpret_cast<const uint2 *>(qp));
    const __nv_bfloat16 *qb = reinterpret_cast<const __nv_bfloat16 *>(&qpack);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qb[i]) * bl::INV_SQRT_HEAD;

    int kvh = qh / (DF_Q_HEADS / DF_KV_HEADS);
    int64_t head_off = (int64_t)kvh * DF_HEAD_DIM + d0;

    float rmax = -1e38f;
    float rsum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Pipeline ring reads and dot products. The online softmax still
    // consumes scores in exactly the same per-warp order. Leave any
    // partial group and the speculative block to the scalar tail.
    constexpr int PIPE = 8;
    int64_t p = lo + wid;
    for (; p + 4 * (PIPE - 1) < frontier; p += 4 * PIPE) {
        uint2 keys[PIPE], values[PIPE];
        float scores[PIPE];
        #pragma unroll
        for (int j = 0; j < PIPE; ++j) {
            int64_t off = ((p + 4 * j) & DF_RING_MASK) * DF_KV_DIM + head_off;
            keys[j] = __ldg(reinterpret_cast<const uint2 *>(k_ring + off));
            values[j] = __ldg(reinterpret_cast<const uint2 *>(v_ring + off));
        }
        #pragma unroll
        for (int j = 0; j < PIPE; ++j) {
            const auto *kb = reinterpret_cast<const __nv_bfloat16 *>(&keys[j]);
            float dot = qv[0] * __bfloat162float(kb[0]) + qv[1] * __bfloat162float(kb[1])
                      + qv[2] * __bfloat162float(kb[2]) + qv[3] * __bfloat162float(kb[3]);
            scores[j] = bl::warp_sum(dot);
        }
        #pragma unroll
        for (int j = 0; j < PIPE; ++j) {
            const auto *vb = reinterpret_cast<const __nv_bfloat16 *>(&values[j]);
            float nmax = fmaxf(rmax, scores[j]);
            float alpha = (rsum > 0.0f) ? expf(rmax - nmax) : 0.0f;
            float w = expf(scores[j] - nmax);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(acc[i], alpha, w * __bfloat162float(vb[i]));
            rsum = fmaf(rsum, alpha, w);
            rmax = nmax;
        }
    }
    for (; p <= hi; p += 4) {
        const __nv_bfloat16 *kp;
        const __nv_bfloat16 *vp;
        if (p < frontier) {
            int64_t slot = p & DF_RING_MASK;
            kp = k_ring + slot * DF_KV_DIM + head_off;
            vp = v_ring + slot * DF_KV_DIM + head_off;
        } else {
            int64_t bi = p - frontier;
            kp = k_blk + bi * DF_KV_DIM + head_off;
            vp = v_blk + bi * DF_KV_DIM + head_off;
        }
        uint2 kpack = __ldg(reinterpret_cast<const uint2 *>(kp));
        const __nv_bfloat16 *kb = reinterpret_cast<const __nv_bfloat16 *>(&kpack);
        float dot = qv[0] * __bfloat162float(kb[0]) + qv[1] * __bfloat162float(kb[1])
                  + qv[2] * __bfloat162float(kb[2]) + qv[3] * __bfloat162float(kb[3]);
        float score = bl::warp_sum(dot);

        uint2 vpack = __ldg(reinterpret_cast<const uint2 *>(vp));
        const __nv_bfloat16 *vb = reinterpret_cast<const __nv_bfloat16 *>(&vpack);

        float nmax = fmaxf(rmax, score);
        float alpha = (rsum > 0.0f) ? expf(rmax - nmax) : 0.0f;
        float w = expf(score - nmax);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(acc[i], alpha, w * __bfloat162float(vb[i]));
        rsum = fmaf(rsum, alpha, w);
        rmax = nmax;
    }

    __shared__ float sm_max[4];
    __shared__ float sm_sum[4];
    __shared__ float sm_acc[4][DF_HEAD_DIM];
    if (lane == 0) { sm_max[wid] = rmax; sm_sum[wid] = rsum; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][d0 + i] = acc[i];
    __syncthreads();

    int d = threadIdx.x;
    float gmax = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_sum[w] > 0.0f) gmax = fmaxf(gmax, sm_max[w]);
    }
    float gsum = 0.0f;
    float go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_sum[w] > 0.0f) {
            float sc = expf(sm_max[w] - gmax);
            gsum += sm_sum[w] * sc;
            go += sm_acc[w][d] * sc;
        }
    }
    float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    out[((int64_t)qi * DF_Q_HEADS + qh) * DF_HEAD_DIM + d] = bl::to_bf16(go * inv);
}

// ---- 10. Exact 2-Stage Top-16 Extraction (descending score, lower token id wins ties!) ----
__device__ __forceinline__ bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Stage 1: 64 tiles per row; each CTA extracts exact top-16 from its vocab slice
__global__ void df_topk16_stage1_kernel(const float *__restrict__ logits, int32_t rows, int32_t vocab,
                                        float *__restrict__ tile_vals, int32_t *__restrict__ tile_ids) {
    int tile = blockIdx.x; // 0..63
    int r = blockIdx.y;    // 0..rows-1
    int tid = threadIdx.x; // 0..255
    if (r >= rows) return;

    int per_tile = (vocab + DF_TOPK_TILES - 1) / DF_TOPK_TILES;
    int beg = tile * per_tile;
    int end = beg + per_tile;
    if (end > vocab) end = vocab;

    const float *row = logits + (int64_t)r * vocab;

    // Each thread tracks a local sorted top-16? Wait: 256 threads x 16 = 4096 registers (too heavy).
    // Instead: maintain per-thread top-2 or do 16 fast block-argmax passes over thread-local top-K?
    // Even faster & exact: each thread keeps its local top-4 (only 8 regs!), or since per_tile ~ 3126
    // (only 13 elements per thread!!), keep ALL <= 16 elements per thread in registers!
    // Check: 200058 / (64 * 256) = 12.2 elements per thread!! Every single element fits in 16 regs!
    float lv[16];
    int32_t li[16];
    int cnt = 0;
    for (int idx = beg + tid; idx < end; idx += 256) {
        if (cnt < 16) {
            lv[cnt] = row[idx];
            li[cnt] = idx;
            cnt++;
        } else {
            // Only needed if vocab > 262144: evict min of local 16
            float v = row[idx];
            int min_j = 0;
            for (int j = 1; j < 16; ++j) {
                if (better_cand(lv[min_j], li[min_j], lv[j], li[j])) min_j = j;
            }
            if (better_cand(v, idx, lv[min_j], li[min_j])) {
                lv[min_j] = v;
                li[min_j] = idx;
            }
        }
    }

    __shared__ float sw_v[8];
    __shared__ int32_t sw_i[8];
    __shared__ int32_t s_best_tid;
    int wid = tid >> 5;
    int lane = tid & 31;

    int out_base = (r * DF_TOPK_TILES + tile) * DF_TOPK;
    for (int k = 0; k < DF_TOPK; ++k) {
        // Find each thread's best remaining item
        float bv = -1e38f;
        int32_t bi = 0x7fffffff;
        int best_j = -1;
        for (int j = 0; j < cnt; ++j) {
            if (better_cand(lv[j], li[j], bv, bi)) {
                bv = lv[j];
                bi = li[j];
                best_j = j;
            }
        }
        // Warp reduction
        float rv = bv;
        int32_t ri = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (better_cand(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) { sw_v[wid] = rv; sw_i[wid] = ri; }
        __syncthreads();
        if (tid == 0) {
            float gv = sw_v[0];
            int32_t gi = sw_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (better_cand(sw_v[w], sw_i[w], gv, gi)) { gv = sw_v[w]; gi = sw_i[w]; }
            }
            tile_vals[out_base + k] = gv;
            tile_ids[out_base + k] = gi;
            s_best_tid = gi;
        }
        __syncthreads();
        if (best_j >= 0 && bi == s_best_tid) {
            lv[best_j] = -1e38f;
            li[best_j] = 0x7fffffff;
        }
        __syncthreads();
    }
}

// Stage 2: Merge 64 * 16 = 1024 tile candidates per row -> exact global top-16
__global__ void df_topk16_stage2_kernel(const float *__restrict__ tile_vals,
                                        const int32_t *__restrict__ tile_ids,
                                        int32_t rows,
                                        float *__restrict__ out_vals,
                                        int32_t *__restrict__ out_ids) {
    int r = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (4 candidates per thread -> 1024 total!)
    if (r >= rows) return;

    int base = r * DF_TOPK_TILES * DF_TOPK;
    float lv[4];
    int32_t li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = tid + j * 256;
        lv[j] = tile_vals[base + p];
        li[j] = tile_ids[base + p];
    }

    __shared__ float sw_v[8];
    __shared__ int32_t sw_i[8];
    __shared__ int32_t s_win_id;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int k = 0; k < DF_TOPK; ++k) {
        float bv = -1e38f;
        int32_t bi = 0x7fffffff;
        int bj = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (better_cand(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; bj = j; }
        }
        float rv = bv;
        int32_t ri = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (better_cand(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) { sw_v[wid] = rv; sw_i[wid] = ri; }
        __syncthreads();
        if (tid == 0) {
            float gv = sw_v[0];
            int32_t gi = sw_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (better_cand(sw_v[w], sw_i[w], gv, gi)) { gv = sw_v[w]; gi = sw_i[w]; }
            }
            out_vals[r * DF_TOPK + k] = gv;
            out_ids[r * DF_TOPK + k] = gi;
            s_win_id = gi;
        }
        __syncthreads();
        if (bj >= 0 && bi == s_win_id) {
            lv[bj] = -1e38f;
            li[bj] = 0x7fffffff;
        }
        __syncthreads();
    }
}

// ---- 11. DFlash2 Markov selector: one warp per candidate ----
__global__ void df_select_path_kernel(const float *__restrict__ topk_vals,
                                      const int32_t *__restrict__ topk_ids,
                                      const float *__restrict__ g_proj,
                                      const __nv_bfloat16 *__restrict__ pred_cb,
                                      const __nv_bfloat16 *__restrict__ succ_cb,
                                      const int64_t *__restrict__ anchor_dev,
                                      int32_t slots, float softcap,
                                      int64_t *__restrict__ out_drafts, cudaGraphConditionalHandle choice,
                                      int64_t *__restrict__ width_out) {
    float inv_confidence = 1.0f;
    int width = slots + 1;
    int lane = threadIdx.x & 31;
    int c = threadIdx.x >> 5;
    __shared__ int64_t pred;
    __shared__ float scores[DF_TOPK];
    if (threadIdx.x == 0) pred = anchor_dev[0];
    __syncthreads();
    for (int i = 0; i < slots; ++i) {
        int32_t cid = topk_ids[i * DF_TOPK + c];
        // Each warp reduces the eight original rank groups independently.
        // Then use the old 256-thread block_sum tree, including zero lanes.
        float partial[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = j * 32 + lane;
            float pg = __bfloat162float(pred_cb[pred * DF_RANK + r]) * g_proj[i * DF_RANK + r];
            float prod = pg * __bfloat162float(succ_cb[(int64_t)cid * DF_RANK + r]);
            partial[j] = bl::warp_sum(prod);
        }
        float sum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lane == j) sum = partial[j];
        }
        float dot = bl::warp_sum(sum);
        if (lane == 0) {
            float raw = topk_vals[i * DF_TOPK + c] + dot;
            scores[c] = (softcap > 0.0f) ? bl::softcapf(raw, softcap) : raw;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float best = -1e38f;
            int index = 0;
            #pragma unroll
            for (int j = 0; j < DF_TOPK; ++j) {
                if (scores[j] > best) { best = scores[j]; index = j; }
            }
            pred = topk_ids[i * DF_TOPK + index];
            out_drafts[i] = pred;
            if (width_out && width > slots) {
                // Approximate the chance that the entire draft prefix
                // matches using the top-16 conditional scores. Confidence
                // changes the amount of work only. The target still has
                // to match every accepted token.
                float z = 0;
                #pragma unroll
                for (int j = 0; j < DF_TOPK; ++j) z += __expf(scores[j] - best);
                inv_confidence *= z;
                if (inv_confidence > 3.5f) width = i + 1;
            }
        }
        __syncthreads();
    }
    if (width_out && threadIdx.x == 0) {
        *width_out = width;
        cudaGraphSetConditional(choice, width - 1);
    }
}

} // namespace

extern "C" {

int32_t bl_df_linear(uint64_t x_bf16, int32_t M, int32_t K,
                     uint64_t w_data, uint64_t w_scale_f32, int32_t N,
                     uint64_t out_bf16, uint64_t out_f32) {
    if (M <= 0 || M > bl::MAX_PREFILL_M || K <= 0 || (K % 16) != 0 || N <= 0) return -1;
    if ((K % 128) == 0) {
        dim3 blocks((N + 15) / 16, (M + 7) / 8);
        if (w_scale_f32 != 0) {
            df_linear_mma_kernel<true><<<blocks, 8 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
                bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), N,
                bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
        } else {
            df_linear_mma_kernel<false><<<blocks, 8 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
                bl::as_ptr(w_data), nullptr, N,
                bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    if (M > 8) return -1; // scalar fallback has one 8-row tile
    int blocks = (N + 7) / 8;
    if (w_scale_f32 != 0) {
        df_linear_kernel<true><<<blocks, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), N,
            bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
    } else {
        df_linear_kernel<false><<<blocks, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
            bl::as_ptr(w_data), nullptr, N,
            bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_swiglu_linear(uint64_t x_bf16, int32_t M, int32_t K,
                            uint64_t wg_data, uint64_t wg_scale_f32,
                            uint64_t wu_data, uint64_t wu_scale_f32,
                            int32_t N, uint64_t out_bf16) {
    if (M <= 0 || M > 8 || K <= 0 || (K % 16) != 0 || N <= 0) return -1;
    if ((K % 128) == 0) {
        int blocks = (N + 15) / 16;
        if (wg_scale_f32 != 0) {
            df_swiglu_mma_kernel<true><<<blocks, 6 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
                bl::as_ptr(wg_data), bl::as_t<const float>(wg_scale_f32),
                bl::as_ptr(wu_data), bl::as_t<const float>(wu_scale_f32),
                N, bl::as_t<__nv_bfloat16>(out_bf16));
        } else {
            df_swiglu_mma_kernel<false><<<blocks, 6 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
                bl::as_ptr(wg_data), nullptr,
                bl::as_ptr(wu_data), nullptr,
                N, bl::as_t<__nv_bfloat16>(out_bf16));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    int blocks = (N + 7) / 8;
    if (wg_scale_f32 != 0) {
        df_swiglu_linear_kernel<true><<<blocks, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
            bl::as_ptr(wg_data), bl::as_t<const float>(wg_scale_f32),
            bl::as_ptr(wu_data), bl::as_t<const float>(wu_scale_f32),
            N, bl::as_t<__nv_bfloat16>(out_bf16));
    } else {
        df_swiglu_linear_kernel<false><<<blocks, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, K,
            bl::as_ptr(wg_data), nullptr,
            bl::as_ptr(wu_data), nullptr,
            N, bl::as_t<__nv_bfloat16>(out_bf16));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_rmsnorm(uint64_t x_bf16, uint64_t w_bf16, int32_t M, int32_t H, uint64_t out_bf16) {
    if (M <= 0 || H <= 0) return -1;
    df_rmsnorm_kernel<<<M, 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(x_bf16),
        bl::as_t<const __nv_bfloat16>(w_bf16),
        M, H, bl::as_t<__nv_bfloat16>(out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_ctx_kv_write(uint64_t kv_raw_bf16, uint64_t k_norm_w_bf16,
                           int64_t pos0, int32_t n_toks,
                           uint64_t k_ring_bf16, uint64_t v_ring_bf16) {
    if (n_toks <= 0 || n_toks > bl::MAX_PREFILL_M) return -1;
    dim3 grid(DF_KV_HEADS, n_toks);
    df_ctx_kv_write_kernel<<<grid, 64, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(kv_raw_bf16),
        bl::as_t<const __nv_bfloat16>(k_norm_w_bf16),
        pos0, n_toks,
        bl::as_t<__nv_bfloat16>(k_ring_bf16),
        bl::as_t<__nv_bfloat16>(v_ring_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_embed_block(uint64_t embed_bf16, uint64_t embed_norm_f32, int32_t use_embed_norm,
                          uint64_t anchor_i64_dev, int64_t mask_tok,
                          uint64_t ln0_w_bf16, int32_t B,
                          uint64_t x_out_bf16, uint64_t norm0_out_bf16) {
    if (B <= 0 || B > 8) return -1;
    df_embed_block_kernel<<<B, 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(embed_bf16),
        bl::as_t<const float>(embed_norm_f32),
        use_embed_norm,
        bl::as_t<const int64_t>(anchor_i64_dev),
        mask_tok,
        bl::as_t<const __nv_bfloat16>(ln0_w_bf16),
        B,
        bl::as_t<__nv_bfloat16>(x_out_bf16),
        bl::as_t<__nv_bfloat16>(norm0_out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_conv_prepare(uint64_t x_bf16, uint64_t proj_bf16, uint64_t base_kernel_bf16,
                           int32_t B, uint64_t y_out_bf16) {
    if (B <= 0 || B > 8) return -1;
    df_conv_prepare_kernel<<<B, 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(x_bf16),
        bl::as_t<const __nv_bfloat16>(proj_bf16),
        bl::as_t<const __nv_bfloat16>(base_kernel_bf16),
        B, bl::as_t<__nv_bfloat16>(y_out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_conv_finish_add_rmsnorm(uint64_t sub_bf16, uint64_t proj_bf16,
                                      uint64_t base_kernel_bf16, uint64_t res_inout_bf16,
                                      uint64_t norm_w_bf16, int32_t B, int32_t norm_start_row,
                                      uint64_t norm_out_bf16) {
    if (B <= 0 || B > 8) return -1;
    df_conv_finish_add_rmsnorm_kernel<<<B, 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(sub_bf16),
        bl::as_t<const __nv_bfloat16>(proj_bf16),
        bl::as_t<const __nv_bfloat16>(base_kernel_bf16),
        bl::as_t<__nv_bfloat16>(res_inout_bf16),
        bl::as_t<const __nv_bfloat16>(norm_w_bf16),
        B, norm_start_row, bl::as_t<__nv_bfloat16>(norm_out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_qk_norm_rope(uint64_t qkv_bf16, uint64_t q_norm_w_bf16, uint64_t k_norm_w_bf16,
                           uint64_t frontier_i64_dev, int32_t B,
                           uint64_t q_out_bf16, uint64_t k_out_bf16, uint64_t v_out_bf16) {
    if (B <= 0 || B > 8) return -1;
    dim3 grid(DF_Q_HEADS + DF_KV_HEADS, B);
    df_qk_norm_rope_kernel<<<grid, 64, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(qkv_bf16),
        bl::as_t<const __nv_bfloat16>(q_norm_w_bf16),
        bl::as_t<const __nv_bfloat16>(k_norm_w_bf16),
        bl::as_t<const int64_t>(frontier_i64_dev),
        B,
        bl::as_t<__nv_bfloat16>(q_out_bf16),
        bl::as_t<__nv_bfloat16>(k_out_bf16),
        bl::as_t<__nv_bfloat16>(v_out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_swa_attn(uint64_t q_bf16, uint64_t k_blk_bf16, uint64_t v_blk_bf16,
                       uint64_t k_ring_bf16, uint64_t v_ring_bf16,
                       uint64_t frontier_i64_dev, int32_t B, int32_t is_causal,
                       uint64_t out_bf16) {
    if (B <= 0 || B > 8) return -1;
    dim3 grid(DF_Q_HEADS, B);
    df_swa_attn_kernel<<<grid, 128, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(q_bf16),
        bl::as_t<const __nv_bfloat16>(k_blk_bf16),
        bl::as_t<const __nv_bfloat16>(v_blk_bf16),
        bl::as_t<const __nv_bfloat16>(k_ring_bf16),
        bl::as_t<const __nv_bfloat16>(v_ring_bf16),
        bl::as_t<const int64_t>(frontier_i64_dev),
        B, is_causal,
        bl::as_t<__nv_bfloat16>(out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_df_topk16(uint64_t logits_f32, int32_t rows, int32_t vocab,
                     uint64_t out_vals_f32, uint64_t out_ids_i32) {
    if (rows <= 0 || rows > 8 || vocab < DF_TOPK) return -1;
    if (!ensure_df_scratch()) return -3;
    dim3 g1(DF_TOPK_TILES, rows);
    df_topk16_stage1_kernel<<<g1, 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(logits_f32), rows, vocab,
        g_topk_tile_vals, g_topk_tile_ids);
    if (cudaGetLastError() != cudaSuccess) return -2;
    df_topk16_stage2_kernel<<<rows, 256, 0, bl::g_stream>>>(
        g_topk_tile_vals, g_topk_tile_ids, rows,
        bl::as_t<float>(out_vals_f32), bl::as_t<int32_t>(out_ids_i32));
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int32_t bl_df_select_path(uint64_t topk_vals_f32, uint64_t topk_ids_i32,
                          uint64_t g_proj_f32, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16,
                          uint64_t anchor_i64_dev, int32_t slots, float softcap,
                          uint64_t out_drafts_i64) {
    if (slots <= 0 || slots > 7) return -1;
    df_select_path_kernel<<<1, 32 * DF_TOPK, 0, bl::g_stream>>>(
        bl::as_t<const float>(topk_vals_f32),
        bl::as_t<const int32_t>(topk_ids_i32),
        bl::as_t<const float>(g_proj_f32),
        bl::as_t<const __nv_bfloat16>(pred_cb_bf16),
        bl::as_t<const __nv_bfloat16>(succ_cb_bf16),
        bl::as_t<const int64_t>(anchor_i64_dev),
        slots, softcap,
        bl::as_t<int64_t>(out_drafts_i64), bl::g_draft_width, bl::g_width_out);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
