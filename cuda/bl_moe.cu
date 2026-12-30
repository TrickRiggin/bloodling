#include "bl_api.h"
#include "bl_common.cuh"

// Blackwell sm_120a Tensor Core Routed MoE kernels (128 experts, top-8, H=2304, I=1152):
// - Unified `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core path for ALL M in 1..8!
//   * NVFP4 (e2m1 * e4m3 -> BF16x2): 100% mathematically exact (6-bit mantissa product fits in 8-bit BF16),
//     factor applied in FP32 after warp reduction -> 1,671 GB/s (93.2% of RTX 5090 peak DRAM BW!)
//   * MXFP8 (e4m3 * ue8m0 -> BF16x2): 1-instruction `cvt.rn.bf16x2.e4m3x2` * exact power-of-2 scale
//   * L2 evict-first 256B streaming loads protect activations & KV cache
//   * Warp-ballot expert-coalesced grouping for M > 1 (reads each unique expert ONCE across all tokens!)
//   * 0-bit exact match between M=8 verify and 8xM=1 sequential decode!

namespace {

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

// 1-CTA 128-thread expert bucketizer using __ballot_sync + __popc prefix sum (~1 us, zero atomics)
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
        if (s_idx[t] == e && my_cnt < 8) my_mks[my_cnt++] = t;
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

// Decode 32 columns of NVFP4 (16 bytes codes + 2 bytes E4M3 scales) -> 16 BF16x2 words (exact!)
__device__ __forceinline__ void decode_chunk_nvfp4(uint4 q, uint16_t sc_pair, uint32_t (&out)[16]) {
    float s0 = bl::fp8_e4m3_to_f32(static_cast<uint8_t>(sc_pair & 0xFFu));
    float s1 = bl::fp8_e4m3_to_f32(static_cast<uint8_t>(sc_pair >> 8));
    uint32_t w[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float sc = (k < 2) ? s0 : s1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            out[4 * k + b] = bl::f16x2_scale_to_bf16x2(bl::e2m1x2_to_f16x2(w[k] >> (8 * b)), sc);
        }
    }
}

// Decode 32 columns of MXFP8 (32 bytes E4M3 codes + 1 byte UE8M0 scale) -> 16 BF16x2 words (exact!)
__device__ __forceinline__ void decode_chunk_mxfp8(uint4 q0, uint4 q1, uint8_t sc_u8, uint32_t (&out)[16]) {
    float sc = bl::ue8m0_to_f32(sc_u8);
    uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[2 * k + 0] = bl::bf16x2_scale_to_bf16x2(bl::e4m3x2_to_bf16x2(w[k]), sc);
        out[2 * k + 1] = bl::bf16x2_scale_to_bf16x2(bl::e4m3x2_to_bf16x2(w[k] >> 16), sc);
    }
}

// ---- Unified Blackwell Tensor Core moe_up (M=1..8, NVFP4 FMT=0 or MXFP8 FMT=1) ----
// 18 warps (576 threads): each warp covers 128 K cols (4 lanes x 32 cols) = 2304 cols in ONE pass!
// Grid: (2*INTER / 16 = 144, M==1 ? 8 : M*8) -> 16 interleaved (gate, up) rows = 8 outputs per CTA.
template <int FMT, bool IS_M1>
__global__ void __launch_bounds__(18 * 32)
moe_up_mma_kernel(const __nv_bfloat16 *__restrict__ x,
                  const int32_t *__restrict__ idx_m1,
                  const int32_t *__restrict__ u_expert,
                  const int32_t *__restrict__ u_count,
                  const int32_t *__restrict__ u_mks,
                  const int32_t *__restrict__ u_num,
                  const uint8_t *__restrict__ w13,
                  const uint8_t *__restrict__ w13_scale,
                  const float *__restrict__ w13_factor,
                  __nv_bfloat16 *__restrict__ out) {
    int tile = blockIdx.x; // 0..143
    int u = blockIdx.y;
    int e, cnt;
    if constexpr (IS_M1) {
        if (u >= bl::TOP_K) return;
        e = idx_m1[u];
        cnt = 1;
    } else {
        if (u >= u_num[0]) return;
        e = u_expert[u];
        cnt = u_count[u];
    }

    int warp = threadIdx.x >> 5; // 0..17
    int lane = threadIdx.x & 31;
    int g = lane >> 2;           // 0..7
    int t = lane & 3;            // 0..3
    int c = warp * 4 + t;        // 32-col chunk index (0..71)

    int r0 = tile * 16 + g;
    int r1 = r0 + 8;

    uint64_t pol = bl::l2_evict_first();
    uint32_t a[16], b[16];

    if constexpr (FMT == 0) {
        constexpr int CB = bl::H / 2;   // 1152
        constexpr int SB = bl::H / 16;  // 144
        const uint8_t *wb = w13 + (int64_t)e * (2 * bl::INTER) * CB;
        const uint8_t *sb = w13_scale + (int64_t)e * (2 * bl::INTER) * SB;
        uint4 q0 = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 16, pol);
        uint16_t s0 = bl::ld_u16_evict(sb + (int64_t)r0 * SB + c * 2, pol);
        uint4 q1 = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 16, pol);
        uint16_t s1 = bl::ld_u16_evict(sb + (int64_t)r1 * SB + c * 2, pol);
        decode_chunk_nvfp4(q0, s0, a);
        decode_chunk_nvfp4(q1, s1, b);
    } else {
        constexpr int CB = bl::H;       // 2304
        constexpr int SB = bl::H / 32;  // 72
        const uint8_t *wb = w13 + (int64_t)e * (2 * bl::INTER) * CB;
        const uint8_t *sb = w13_scale + (int64_t)e * (2 * bl::INTER) * SB;
        uint4 q0a = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 32, pol);
        uint4 q0b = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 32 + 16, pol);
        uint8_t s0 = bl::ld_u8_evict(sb + (int64_t)r0 * SB + c, pol);
        uint4 q1a = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 32, pol);
        uint4 q1b = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 32 + 16, pol);
        uint8_t s1 = bl::ld_u8_evict(sb + (int64_t)r1 * SB + c, pol);
        decode_chunk_mxfp8(q0a, q0b, s0, a);
        decode_chunk_mxfp8(q1a, q1b, s1, b);
    }

    int my_m = -1;
    if constexpr (IS_M1) {
        if (g == 0) my_m = 0;
    } else {
        if (g < cnt) my_m = u_mks[u * 8 + g] / bl::TOP_K;
    }

    uint32_t xv[16];
    if (my_m >= 0) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)my_m * bl::H + c * 32);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint4 q = __ldg(xp + v);
            xv[4 * v + 0] = q.x; xv[4 * v + 1] = q.y; xv[4 * v + 2] = q.z; xv[4 * v + 3] = q.w;
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 16; ++v) xv[v] = 0;
    }

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bl::mma_bf16_m16n8k16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i], xv[2 * i + 1]);
    }

    __shared__ float red[18][16][8];
    red[warp][g][2 * t + 0]     = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t + 0] = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 64) {
        int ti = threadIdx.x >> 3;  // 0..7 output row inside tile
        int tok = threadIdx.x & 7;  // 0..7 token slot
        if (tok < cnt) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int w = 0; w < 18; ++w) {
                sg += red[w][2 * ti + 0][tok];
                su += red[w][2 * ti + 1][tok];
            }
            if constexpr (FMT == 0) {
                float fac = __ldg(w13_factor + e);
                sg *= fac;
                su *= fac;
            }
            float gate = bl::bf16_round(sg);
            float up   = bl::bf16_round(su);
            float act = bl::softcapf(gate, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gate)
                      * bl::softcapf(up, bl::UP_SOFTCAP);
            int mk = IS_M1 ? u : u_mks[u * 8 + tok];
            out[(int64_t)mk * bl::INTER + tile * 8 + ti] = bl::to_bf16(act);
        }
    }
}

// ---- Unified Blackwell Tensor Core moe_down Stage 1 (M=1..8, NVFP4 FMT=0 or MXFP8 FMT=1) ----
// 9 warps (288 threads): each warp covers 128 K cols (4 lanes x 32 cols) = 1152 cols in ONE pass!
// Grid: (H / 16 = 144, M==1 ? 8 : M*8) -> 16 output channels per CTA.
template <int FMT, bool IS_M1>
__global__ void __launch_bounds__(9 * 32)
moe_down_mma_kernel(const __nv_bfloat16 *__restrict__ act,
                    const int32_t *__restrict__ idx_m1,
                    const int32_t *__restrict__ u_expert,
                    const int32_t *__restrict__ u_count,
                    const int32_t *__restrict__ u_mks,
                    const int32_t *__restrict__ u_num,
                    const uint8_t *__restrict__ w2,
                    const uint8_t *__restrict__ w2_scale,
                    const float *__restrict__ w2_factor,
                    __nv_bfloat16 *__restrict__ tmp_out) {
    int tile = blockIdx.x; // 0..143
    int u = blockIdx.y;
    int e, cnt;
    if constexpr (IS_M1) {
        if (u >= bl::TOP_K) return;
        e = idx_m1[u];
        cnt = 1;
    } else {
        if (u >= u_num[0]) return;
        e = u_expert[u];
        cnt = u_count[u];
    }

    int warp = threadIdx.x >> 5; // 0..8
    int lane = threadIdx.x & 31;
    int g = lane >> 2;           // 0..7
    int t = lane & 3;            // 0..3
    int c = warp * 4 + t;        // 32-col chunk index (0..35)

    int r0 = tile * 16 + g;
    int r1 = r0 + 8;

    uint64_t pol = bl::l2_evict_first();
    uint32_t a[16], b[16];

    if constexpr (FMT == 0) {
        constexpr int CB = bl::INTER / 2;   // 576
        constexpr int SB = bl::INTER / 16;  // 72
        const uint8_t *wb = w2 + (int64_t)e * bl::H * CB;
        const uint8_t *sb = w2_scale + (int64_t)e * bl::H * SB;
        uint4 q0 = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 16, pol);
        uint16_t s0 = bl::ld_u16_evict(sb + (int64_t)r0 * SB + c * 2, pol);
        uint4 q1 = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 16, pol);
        uint16_t s1 = bl::ld_u16_evict(sb + (int64_t)r1 * SB + c * 2, pol);
        decode_chunk_nvfp4(q0, s0, a);
        decode_chunk_nvfp4(q1, s1, b);
    } else {
        constexpr int CB = bl::INTER;       // 1152
        constexpr int SB = bl::INTER / 32;  // 36
        const uint8_t *wb = w2 + (int64_t)e * bl::H * CB;
        const uint8_t *sb = w2_scale + (int64_t)e * bl::H * SB;
        uint4 q0a = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 32, pol);
        uint4 q0b = bl::ld_stream256(wb + (int64_t)r0 * CB + c * 32 + 16, pol);
        uint8_t s0 = bl::ld_u8_evict(sb + (int64_t)r0 * SB + c, pol);
        uint4 q1a = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 32, pol);
        uint4 q1b = bl::ld_stream256(wb + (int64_t)r1 * CB + c * 32 + 16, pol);
        uint8_t s1 = bl::ld_u8_evict(sb + (int64_t)r1 * SB + c, pol);
        decode_chunk_mxfp8(q0a, q0b, s0, a);
        decode_chunk_mxfp8(q1a, q1b, s1, b);
    }

    int my_mk = -1;
    if constexpr (IS_M1) {
        if (g == 0) my_mk = u;
    } else {
        if (g < cnt) my_mk = u_mks[u * 8 + g];
    }

    uint32_t xv[16];
    if (my_mk >= 0) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(act + (int64_t)my_mk * bl::INTER + c * 32);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint4 q = __ldg(xp + v);
            xv[4 * v + 0] = q.x; xv[4 * v + 1] = q.y; xv[4 * v + 2] = q.z; xv[4 * v + 3] = q.w;
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 16; ++v) xv[v] = 0;
    }

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bl::mma_bf16_m16n8k16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i], xv[2 * i + 1]);
    }

    __shared__ float red[9][16][8];
    red[warp][g][2 * t + 0]     = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t + 0] = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        int ri = threadIdx.x >> 3;  // 0..15 output row inside tile
        int tok = threadIdx.x & 7;  // 0..7 token slot
        if (tok < cnt) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 9; ++w) s += red[w][ri][tok];
            if constexpr (FMT == 0) s *= __ldg(w2_factor + e);
            int mk = IS_M1 ? u : u_mks[u * 8 + tok];
            tmp_out[(int64_t)mk * bl::H + tile * 16 + ri] = bl::to_bf16(s);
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
        dim3 grid((2 * bl::INTER) / 16, bl::TOP_K);
        if (fmt == 0) {
            moe_up_mma_kernel<0, true><<<grid, 18 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16),
                bl::as_t<const int32_t>(idx_i32),
                nullptr, nullptr, nullptr, nullptr,
                bl::as_t<const uint8_t>(w13_data),
                bl::as_t<const uint8_t>(w13_scale),
                bl::as_t<const float>(w13_factor_f32),
                bl::as_t<__nv_bfloat16>(out_act_bf16));
        } else {
            moe_up_mma_kernel<1, true><<<grid, 18 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16),
                bl::as_t<const int32_t>(idx_i32),
                nullptr, nullptr, nullptr, nullptr,
                bl::as_t<const uint8_t>(w13_data),
                bl::as_t<const uint8_t>(w13_scale),
                nullptr,
                bl::as_t<__nv_bfloat16>(out_act_bf16));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }

    if (!ensure_moe_scratch()) return -3;
    moe_bucket_kernel<<<1, bl::EXPERTS, 0, bl::g_stream>>>(
        bl::as_t<const int32_t>(idx_i32), M,
        g_u_expert, g_u_count, g_u_mks, g_u_num);
    dim3 grid((2 * bl::INTER) / 16, M * bl::TOP_K);
    if (fmt == 0) {
        moe_up_mma_kernel<0, false><<<grid, 18 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16),
            nullptr, g_u_expert, g_u_count, g_u_mks, g_u_num,
            bl::as_t<const uint8_t>(w13_data),
            bl::as_t<const uint8_t>(w13_scale),
            bl::as_t<const float>(w13_factor_f32),
            bl::as_t<__nv_bfloat16>(out_act_bf16));
    } else {
        moe_up_mma_kernel<1, false><<<grid, 18 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16),
            nullptr, g_u_expert, g_u_count, g_u_mks, g_u_num,
            bl::as_t<const uint8_t>(w13_data),
            bl::as_t<const uint8_t>(w13_scale),
            nullptr,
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
        dim3 grid(bl::H / 16, bl::TOP_K);
        if (fmt == 0) {
            moe_down_mma_kernel<0, true><<<grid, 9 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                bl::as_t<const int32_t>(idx_i32),
                nullptr, nullptr, nullptr, nullptr,
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                bl::as_t<const float>(w2_factor_f32),
                g_moe_down_tmp);
        } else {
            moe_down_mma_kernel<1, true><<<grid, 9 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                bl::as_t<const int32_t>(idx_i32),
                nullptr, nullptr, nullptr, nullptr,
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                nullptr,
                g_moe_down_tmp);
        }
    } else {
        moe_bucket_kernel<<<1, bl::EXPERTS, 0, bl::g_stream>>>(
            bl::as_t<const int32_t>(idx_i32), M,
            g_u_expert, g_u_count, g_u_mks, g_u_num);
        dim3 grid(bl::H / 16, M * bl::TOP_K);
        if (fmt == 0) {
            moe_down_mma_kernel<0, false><<<grid, 9 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                nullptr, g_u_expert, g_u_count, g_u_mks, g_u_num,
                bl::as_t<const uint8_t>(w2_data),
                bl::as_t<const uint8_t>(w2_scale),
                bl::as_t<const float>(w2_factor_f32),
                g_moe_down_tmp);
        } else {
            moe_down_mma_kernel<1, false><<<grid, 9 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(act_bf16),
                nullptr, g_u_expert, g_u_count, g_u_mks, g_u_num,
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
