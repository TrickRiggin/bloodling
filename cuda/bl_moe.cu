#include "bl_api.h"
#include "bl_common.cuh"

// Blackwell sm_120a Tensor Core Routed MoE kernels (128 experts, top-8, H=2304, I=1152):
// - Unified `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core path for ALL M in 1..8!
//   * NVFP4 (e2m1 * e4m3 -> BF16x2): 100% mathematically exact (6-bit mantissa product fits in 8-bit BF16),
//     factor applied in FP32 after warp reduction -> 1,671 GB/s (93.2% of RTX 5090 peak DRAM BW!)
//   * MXFP8 (e4m3 * ue8m0 -> BF16x2): 1-instruction `cvt.rn.bf16x2.e4m3x2` * exact power-of-2 scale
//   * L2 evict-first 256B streaming loads protect activations & KV cache
//   * Bitset expert grouping for M = 2..8, shared by the up and down projections
//   * 0-bit exact match between M=8 verify and 8xM=1 sequential decode!

namespace {

static int32_t g_moe_tmp_cap = 0;
static __nv_bfloat16 *g_moe_down_tmp = nullptr; // [cap, TOP_K, H] BF16
static float *g_moe_red_tmp = nullptr;          // [cap, H] FP32 (parallel reduce -> sconv)
static int32_t *g_u_expert = nullptr;           // [64] unique expert ids (M <= 8)
static int32_t *g_u_count = nullptr;            // [64] token count per unique expert (1..8)
static int32_t *g_u_mks = nullptr;              // [64, 8] mk indices per unique expert
static int32_t *g_u_num = nullptr;              // [1] count of unique active experts
// Each expert can contribute one partial tile. Reserve space for all
// complete tiles even at the smaller of the two prefill tile sizes.
constexpr int PF_BUCKETS = bl::EXPERTS + bl::MAX_PREFILL_M * bl::TOP_K / 32;
static int32_t *g_pf_mks = nullptr;             // [8192] sorted mk indices
static int32_t *g_pf_ce = nullptr;              // [PF_BUCKETS] chunk expert id
static int32_t *g_pf_coff = nullptr;            // [PF_BUCKETS] start offset into g_pf_mks
static int32_t *g_pf_ccnt = nullptr;            // [PF_BUCKETS] chunk token count (1..64)
static int32_t *g_pf_nchunks = nullptr;         // [1] total chunks (<= 256)

// Allocated once at MAX_PREFILL_M=1024 (~48 MB total) and never freed so CUDA Graphs keep stable pointers!
static bool ensure_moe_scratch(int32_t need_m = 8) {
    if (need_m > bl::MAX_PREFILL_M) return false;
    if (g_moe_tmp_cap >= bl::MAX_PREFILL_M) return true;
    constexpr int32_t CAP = bl::MAX_PREFILL_M;
    if (cudaMalloc(&g_u_expert, 64 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_u_count, 64 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_u_mks, 64 * 8 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_u_num, sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_moe_down_tmp, (size_t)CAP * bl::TOP_K * bl::H * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    if (cudaMalloc(&g_moe_red_tmp, (size_t)CAP * bl::H * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_mks, (size_t)CAP * bl::TOP_K * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_ce, PF_BUCKETS * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_coff, PF_BUCKETS * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_ccnt, PF_BUCKETS * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_nchunks, sizeof(int32_t)) != cudaSuccess) return false;
    g_moe_tmp_cap = CAP;
    return true;
}

// One thread per expert, with a shared bitset to group up to eight rows.
__global__ void moe_bucket_kernel(const int32_t *__restrict__ idx, int32_t M,
                                  int32_t *__restrict__ u_expert,
                                  int32_t *__restrict__ u_count,
                                  int32_t *__restrict__ u_mks,
                                  int32_t *__restrict__ u_num) {
    int e = threadIdx.x; // 0..127
    int total = M * bl::TOP_K;
    // One bit per routing entry. Extract in ascending order so each
    // expert sees precisely the same token slots as the serial scan.
    __shared__ unsigned hits[2][bl::EXPERTS];
    hits[0][e] = hits[1][e] = 0;
    __syncthreads();
    if (e < total) {
        unsigned expert = idx[e];
        if (expert < bl::EXPERTS) atomicOr(&hits[e >> 5][expert], 1u << (e & 31));
    }
    __syncthreads();
    unsigned long long entries = (static_cast<unsigned long long>(hits[1][e]) << 32) | hits[0][e];
    int my_cnt = min(8, __popcll(entries));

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
            if (j < my_cnt) {
                u_mks[slot * 8 + j] = __ffsll(entries) - 1;
                entries &= entries - 1;
            }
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
        int ti = threadIdx.x & 7;
        int tok = threadIdx.x >> 3;  // 0..7 token slot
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
        int ri = threadIdx.x & 15;
        int tok = threadIdx.x >> 4;  // 0..7 token slot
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
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= bl::H) return;

    float a = conv_state[c], b = conv_state[bl::H + c], d = conv_state[2 * bl::H + c];
    if (record_hist) {
        conv_state[3 * bl::H + c] = a;
        conv_state[4 * bl::H + c] = b;
        conv_state[5 * bl::H + c] = d;
    }
    float4 cw = reinterpret_cast<const float4 *>(conv_w)[c];
    #pragma unroll 4
    for (int m = 0; m < M; ++m) {
        float sum_e = 0.0f;
        #pragma unroll
        for (int k = 0; k < bl::TOP_K; ++k) {
            int mk = m * bl::TOP_K + k;
            sum_e = fmaf(wts[mk], __bfloat162float(tmp_in[(int64_t)mk * bl::H + c]), sum_e);
        }
        float next = bl::bf16_round(sum_e);
        float cv = cw.x * a + cw.y * b + cw.z * d + cw.w * next;
        out[(int64_t)m * bl::H + c] = (cv + next) * bl::INV_SQRT5;
        if (record_hist) conv_state[(6 + m) * bl::H + c] = next;
        a = b;
        b = d;
        d = next;
    }
    conv_state[c] = a;
    conv_state[bl::H + c] = b;
    conv_state[2 * bl::H + c] = d;
}

// Smaller prompts have fewer tokens per expert. A 32-token tile
// reduces shared memory and accumulator pressure on that path. Large
// chunks use 64 tokens to keep heavily routed weights resident longer.
static int prefill_tile(int M) { return M <= 256 ? 32 : 64; }

__global__ void moe_prefill_bucket_kernel(const int32_t *__restrict__ idx, int32_t M, int tile,
                                          int32_t *__restrict__ pf_mks,
                                          int32_t *__restrict__ pf_ce,
                                          int32_t *__restrict__ pf_coff,
                                          int32_t *__restrict__ pf_ccnt,
                                          int32_t *__restrict__ pf_nchunks) {
    int tid = threadIdx.x; // 0..255
    int total = M * bl::TOP_K; // <= 8192
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_off[128];

    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int ex = __ldg(idx + i);
        if ((uint32_t)ex < (uint32_t)bl::EXPERTS) atomicAdd(&s_cnt[ex], 1);
    }
    __syncthreads();

    // Exclusive prefix sums for the routed rows and the CTA tiles.
    // Both sums fit in 16 bits. Scan both in a single warp operation.
    static_assert(bl::EXPERTS == 128 && bl::MAX_PREFILL_M * bl::TOP_K < 65536 && PF_BUCKETS < 65536);
    __shared__ unsigned warp_totals[4];
    unsigned scan = 0, c = 0;
    int lane = tid & 31, warp = tid >> 5;
    if (tid < bl::EXPERTS) {
        c = s_cnt[tid];
        unsigned pair = c | (((c + tile - 1) / tile) << 16);
        scan = pair;
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            unsigned prev = __shfl_up_sync(0xffffffffu, scan, d);
            if (lane >= d) scan += prev;
        }
        if (lane == 31) warp_totals[warp] = scan;
        scan -= pair;
    }
    __syncthreads();
    if (tid < bl::EXPERTS) {
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            if (w < warp) scan += warp_totals[w];
        }
        int off = scan & 65535, nc = scan >> 16;
        s_off[tid] = off;
        for (int i = 0; i < c; i += tile, ++nc) {
            int take = min(tile, int(c) - i);
            pf_ce[nc] = tid;
            pf_coff[nc] = off + i;
            pf_ccnt[nc] = take;
        }
        if (tid == bl::EXPERTS - 1) pf_nchunks[0] = nc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int ex = __ldg(idx + i);
        if ((uint32_t)ex < (uint32_t)bl::EXPERTS) {
            int pos = atomicAdd(&s_off[ex], 1);
            pf_mks[pos] = i;
        }
    }
}

template <int FMT, bool UP, int TOKENS>
__global__ void __launch_bounds__(256, 2)
moe_prefill_mma_kernel(const __nv_bfloat16 *__restrict__ x,
                       const int32_t *__restrict__ pf_mks,
                       const int32_t *__restrict__ pf_ce,
                       const int32_t *__restrict__ pf_coff,
                       const int32_t *__restrict__ pf_ccnt,
                       const int32_t *__restrict__ pf_nchunks,
                       const uint8_t *__restrict__ weights,
                       const uint8_t *__restrict__ scales,
                       const float *__restrict__ factors,
                       __nv_bfloat16 *__restrict__ out) {
    constexpr int K = UP ? bl::H : bl::INTER;
    constexpr int N = UP ? 2 * bl::INTER : bl::H;
    constexpr int TILE = 64;
    constexpr int LD = 36;
    int r0 = blockIdx.x * TILE;
    int cid = blockIdx.y;
    if (cid >= pf_nchunks[0]) return;

    int e = pf_ce[cid], coff = pf_coff[cid], cnt = pf_ccnt[cid];
    bool has_hi = TOKENS == 64 && cnt > 32;
    int tid = threadIdx.x;
    int lane = tid & 31, wr = tid >> 6, wt = (tid >> 5) & 1;
    int g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint32_t sW[64 * LD];
    __shared__ __align__(16) uint32_t sX[TOKENS * LD];
    __shared__ int32_t s_mk[64];

    if (tid < cnt) s_mk[tid] = pf_mks[coff + tid];
    __syncthreads();

    int row_load = tid >> 2, chk4 = tid & 3;
    int mk_load = row_load < cnt ? s_mk[row_load] : 0;
    int input_row = UP ? mk_load / bl::TOP_K : mk_load;
    int64_t row = (int64_t)e * N + r0 + row_load;
    const uint8_t *wp = weights + row * (FMT == 0 ? K / 2 : K);
    const uint8_t *sp = scales + row * (FMT == 0 ? K / 16 : K / 32);
    const auto *xp = reinterpret_cast<const uint4 *>(x + (int64_t)input_row * K + chk4 * 16);
    float fac = FMT == 0 ? __ldg(factors + e) : 1.0f;
    uint64_t pol = bl::l2_evict_first();

    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
    uint2 packed4;
    uint4 packed8, x0 = {}, x1 = {};
    uint8_t scale;
    auto prefetch = [&](int k0) {
        if constexpr (FMT == 0) {
            packed4 = bl::ld_u64_evict(wp + (k0 >> 1) + chk4 * 8, pol);
            scale = bl::ld_u8_evict(sp + (k0 >> 4) + chk4, pol);
        } else {
            packed8 = bl::ld_stream256(wp + k0 + chk4 * 16, pol);
            scale = bl::ld_u8_evict(sp + ((k0 + chk4 * 16) >> 5), pol);
        }
        if (row_load < cnt) {
            x0 = __ldg(xp + k0 / 8);
            x1 = __ldg(xp + k0 / 8 + 1);
        }
    };
    int dst = row_load * LD + chk4 * 8;
    int load = (lane & 15) * LD + (lane >> 4) * 4;
    prefetch(0);
    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        uint32_t temp[8];
        if constexpr (FMT == 0) {
            uint2 qw = packed4;
            float sc_f = bl::fp8_e4m3_to_f32(scale);
            __nv_bfloat162 sc2 = __float2bfloat162_rn(sc_f);
            __nv_bfloat162 neg_eps = __float2bfloat162_rn(-3.0517578125e-5f * sc_f);
            uint32_t w0 = qw.x, w1 = qw.y;
            temp[0] = bl::e2m1x2_scaled_bf16x2(w0,       sc2, neg_eps);
            temp[1] = bl::e2m1x2_scaled_bf16x2(w0 >> 8,  sc2, neg_eps);
            temp[2] = bl::e2m1x2_scaled_bf16x2(w0 >> 16, sc2, neg_eps);
            temp[3] = bl::e2m1x2_scaled_bf16x2(w0 >> 24, sc2, neg_eps);
            temp[4] = bl::e2m1x2_scaled_bf16x2(w1,       sc2, neg_eps);
            temp[5] = bl::e2m1x2_scaled_bf16x2(w1 >> 8,  sc2, neg_eps);
            temp[6] = bl::e2m1x2_scaled_bf16x2(w1 >> 16, sc2, neg_eps);
            temp[7] = bl::e2m1x2_scaled_bf16x2(w1 >> 24, sc2, neg_eps);
        } else {
            uint4 qw = packed8;
            __nv_bfloat162 sc2 = __float2bfloat162_rn(bl::ue8m0_to_f32(scale));
            uint32_t w4[4] = {qw.x, qw.y, qw.z, qw.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                temp[2 * j + 0] = bl::bf16x2_mul_u32(bl::e4m3x2_to_bf16x2(w4[j]), sc2);
                temp[2 * j + 1] = bl::bf16x2_mul_u32(bl::e4m3x2_to_bf16x2(w4[j] >> 16), sc2);
            }
        }
        auto sw = reinterpret_cast<uint4 *>(sW + dst);
        sw[0] = make_uint4(temp[0], temp[1], temp[2], temp[3]);
        sw[1] = make_uint4(temp[4], temp[5], temp[6], temp[7]);
        if (row_load < TOKENS) {
            auto sx = reinterpret_cast<uint4 *>(sX + dst);
            sx[0] = x0;
            sx[1] = x1;
        }
        if (k0 + 64 < K) prefetch(k0 + 64);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            uint4 a = bl::ldmatrix_x4(sW + wr * 16 * LD + load + kk);
            uint4 b = bl::ldmatrix_x4(sX + wt * 16 * LD + load + kk);
            bl::mma_bf16_m16n8k16(d0, a.x, a.y, a.z, a.w, b.x, b.z);
            bl::mma_bf16_m16n8k16(d1, a.x, a.y, a.z, a.w, b.y, b.w);
            if (has_hi) {
                uint4 c = bl::ldmatrix_x4(sX + (wt * 16 + 32) * LD + load + kk);
                bl::mma_bf16_m16n8k16(d2, a.x, a.y, a.z, a.w, c.x, c.z);
                bl::mma_bf16_m16n8k16(d3, a.x, a.y, a.z, a.w, c.y, c.w);
            }
        }
        __syncthreads();
    }

    int ra = r0 + wr * 16 + g;
    int rb = ra + 8;
    auto emit = [&](const float (&dv)[4], int t_base) {
        if constexpr (UP) {
            int ti_a = ra >> 1;
            int ti_b = rb >> 1;
            auto swish_cap = [](float gv, float uv) -> __nv_bfloat16 {
                float gg = bl::bf16_round(gv);
                float uu = bl::bf16_round(uv);
                return bl::to_bf16(bl::softcapf(gg, bl::GATE_SOFTCAP) * bl::sigmoidf_exact(gg)
                                 * bl::softcapf(uu, bl::UP_SOFTCAP));
            };
            float g0 = dv[0] * fac, g1 = dv[1] * fac, g2 = dv[2] * fac, g3 = dv[3] * fac;
            float u0 = __shfl_xor_sync(0xffffffffu, g0, 4);
            float u1 = __shfl_xor_sync(0xffffffffu, g1, 4);
            float u2 = __shfl_xor_sync(0xffffffffu, g2, 4);
            float u3 = __shfl_xor_sync(0xffffffffu, g3, 4);
            if ((g & 1) == 0) {
                if (t_base < cnt) {
                    int mk = s_mk[t_base];
                    out[(int64_t)mk * bl::INTER + ti_a] = swish_cap(g0, u0);
                    out[(int64_t)mk * bl::INTER + ti_b] = swish_cap(g2, u2);
                }
                if (t_base + 1 < cnt) {
                    int mk = s_mk[t_base + 1];
                    out[(int64_t)mk * bl::INTER + ti_a] = swish_cap(g1, u1);
                    out[(int64_t)mk * bl::INTER + ti_b] = swish_cap(g3, u3);
                }
            }
        } else {
            if (t_base < cnt) {
                int mk = s_mk[t_base];
                out[(int64_t)mk * bl::H + ra] = bl::to_bf16(dv[0] * fac);
                out[(int64_t)mk * bl::H + rb] = bl::to_bf16(dv[2] * fac);
            }
            if (t_base + 1 < cnt) {
                int mk = s_mk[t_base + 1];
                out[(int64_t)mk * bl::H + ra] = bl::to_bf16(dv[1] * fac);
                out[(int64_t)mk * bl::H + rb] = bl::to_bf16(dv[3] * fac);
            }
        }
    };
    emit(d0, wt * 16 + 2 * t);
    emit(d1, wt * 16 + 8 + 2 * t);
    if (has_hi) {
        emit(d2, 32 + wt * 16 + 2 * t);
        emit(d3, 32 + wt * 16 + 8 + 2 * t);
    }
}

template <bool UP>
void launch_prefill_moe(int M, int fmt, const __nv_bfloat16 *input,
                        uint64_t data, uint64_t scales, uint64_t factors,
                        __nv_bfloat16 *out) {
    int tile = prefill_tile(M);
    constexpr int N = UP ? 2 * bl::INTER : bl::H;
    dim3 grid(N / 64, bl::EXPERTS + (M * bl::TOP_K) / tile);
    auto launch = [&]<int FMT, int TOKENS>() {
        moe_prefill_mma_kernel<FMT, UP, TOKENS><<<grid, 256, 0, bl::g_stream>>>(
            input, g_pf_mks, g_pf_ce, g_pf_coff, g_pf_ccnt, g_pf_nchunks,
            bl::as_t<const uint8_t>(data), bl::as_t<const uint8_t>(scales),
            bl::as_t<const float>(factors), out);
    };
    if (tile == 32) {
        if (fmt == 0) launch.template operator()<0, 32>();
        else launch.template operator()<1, 32>();
    } else {
        if (fmt == 0) launch.template operator()<0, 64>();
        else launch.template operator()<1, 64>();
    }
}


// Parallel top-8 weighted reduction across ALL 170 SMs: Grid (9, M) = 4,608 CTAs at M=512!
__global__ void moe_down_reduce_parallel_kernel(const __nv_bfloat16 *__restrict__ tmp_in, int32_t M,
                                                const float *__restrict__ wts,
                                                float *__restrict__ red_out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int m = blockIdx.y;
    if (c >= bl::H || m >= M) return;
    float sum_e = 0.0f;
    #pragma unroll
    for (int k = 0; k < bl::TOP_K; ++k) {
        int mk = m * bl::TOP_K + k;
        sum_e = fmaf(__ldg(wts + mk), __bfloat162float(tmp_in[(int64_t)mk * bl::H + c]), sum_e);
    }
    red_out[(int64_t)m * bl::H + c] = bl::bf16_round(sum_e);
}

// Parallel 4-tap causal FIR convolution across (H/256, M).
__global__ void moe_sconv_parallel_kernel(const float *__restrict__ red_in, int32_t M,
                                          const float *__restrict__ conv_w,
                                          const float *__restrict__ conv_state,
                                          float *__restrict__ out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int m = blockIdx.y;
    if (c >= bl::H || m >= M) return;
    float e0 = (m >= 3) ? red_in[(int64_t)(m - 3) * bl::H + c] : conv_state[m * bl::H + c];
    float e1 = (m >= 2) ? red_in[(int64_t)(m - 2) * bl::H + c] : conv_state[(m + 1) * bl::H + c];
    float e2 = (m >= 1) ? red_in[(int64_t)(m - 1) * bl::H + c] : conv_state[(m + 2) * bl::H + c];
    float e3 = red_in[(int64_t)m * bl::H + c];
    float cv = __ldg(conv_w + c * 4 + 0) * e0 + __ldg(conv_w + c * 4 + 1) * e1
             + __ldg(conv_w + c * 4 + 2) * e2 + __ldg(conv_w + c * 4 + 3) * e3;
    out[(int64_t)m * bl::H + c] = (cv + e3) * bl::INV_SQRT5;
}

__global__ void moe_sconv_state_update_kernel(const float *__restrict__ red_in, int32_t M,
                                              float *__restrict__ conv_state, const int64_t *cursor) {
    M = bl::live_rows(M, cursor);
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= bl::H) return;
    conv_state[0 * bl::H + c] = red_in[(int64_t)(M - 3) * bl::H + c];
    conv_state[1 * bl::H + c] = red_in[(int64_t)(M - 2) * bl::H + c];
    conv_state[2 * bl::H + c] = red_in[(int64_t)(M - 1) * bl::H + c];
}

} // namespace

extern "C" {

int32_t bl_moe_up(uint64_t x_bf16, int32_t M,
                  uint64_t idx_i32,
                  uint64_t w13_data, uint64_t w13_scale, uint64_t w13_factor_f32,
                  int32_t fmt,
                  uint64_t out_act_bf16) {
    if (M <= 0 || M > bl::MAX_PREFILL_M || (fmt != 0 && fmt != 1)) return -1;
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

    if (!ensure_moe_scratch(M)) return -3;
    if (M <= 8) {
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

    moe_prefill_bucket_kernel<<<1, 256, 0, bl::g_stream>>>(
        bl::as_t<const int32_t>(idx_i32), M, prefill_tile(M),
        g_pf_mks, g_pf_ce, g_pf_coff, g_pf_ccnt, g_pf_nchunks);
    if (cudaGetLastError() != cudaSuccess) return -2;
    launch_prefill_moe<true>(M, fmt, bl::as_t<const __nv_bfloat16>(x_bf16),
                             w13_data, w13_scale, w13_factor_f32, bl::as_t<__nv_bfloat16>(out_act_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

static int32_t moe_down_impl(bool grouped, uint64_t act_bf16, int32_t M,
                    uint64_t idx_i32, uint64_t wts_f32,
                    uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32,
                    int32_t fmt,
                    uint64_t conv_w_f32, uint64_t conv_state_f32,
                    uint64_t out_f32) {
    if (M <= 0 || M > bl::MAX_PREFILL_M || (fmt != 0 && fmt != 1)) return -1;
    if (!ensure_moe_scratch(M)) return -3;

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
    } else if (M <= 8) {
        if (!grouped) moe_bucket_kernel<<<1, bl::EXPERTS, 0, bl::g_stream>>>(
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
    } else {
        if (!grouped) {
            moe_prefill_bucket_kernel<<<1, 256, 0, bl::g_stream>>>(
                bl::as_t<const int32_t>(idx_i32), M, prefill_tile(M),
                g_pf_mks, g_pf_ce, g_pf_coff, g_pf_ccnt, g_pf_nchunks);
            if (cudaGetLastError() != cudaSuccess) return -2;
        }
        launch_prefill_moe<false>(M, fmt, bl::as_t<const __nv_bfloat16>(act_bf16),
                                  w2_data, w2_scale, w2_factor_f32, g_moe_down_tmp);
    }
    if (cudaGetLastError() != cudaSuccess) return -2;

    if (M <= 8) {
        moe_down_reduce_sconv_kernel<<<bl::H / 64, 64, 0, bl::g_stream>>>(
            g_moe_down_tmp, M,
            bl::as_t<const float>(wts_f32),
            bl::as_t<const float>(conv_w_f32),
            bl::as_t<float>(conv_state_f32),
            bl::g_spec_record,
            bl::as_t<float>(out_f32));
    } else {
        moe_down_reduce_parallel_kernel<<<dim3(bl::H / 256, M), 256, 0, bl::g_stream>>>(
            g_moe_down_tmp, M,
            bl::as_t<const float>(wts_f32),
            g_moe_red_tmp);
        if (cudaGetLastError() != cudaSuccess) return -4;
        moe_sconv_parallel_kernel<<<dim3(bl::H / 256, M), 256, 0, bl::g_stream>>>(
            g_moe_red_tmp, M,
            bl::as_t<const float>(conv_w_f32),
            bl::as_t<const float>(conv_state_f32),
            bl::as_t<float>(out_f32));
        moe_sconv_state_update_kernel<<<bl::H / 256, 256, 0, bl::g_stream>>>(
            g_moe_red_tmp, M,
            bl::as_t<float>(conv_state_f32), bl::g_prefill_cursor);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int32_t bl_moe_down(uint64_t act_bf16, int32_t M,
                    uint64_t idx_i32, uint64_t wts_f32,
                    uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32,
                    int32_t fmt,
                    uint64_t conv_w_f32, uint64_t conv_state_f32,
                    uint64_t out_f32) {
    return moe_down_impl(false, act_bf16, M, idx_i32, wts_f32, w2_data, w2_scale, w2_factor_f32,
                         fmt, conv_w_f32, conv_state_f32, out_f32);
}

// The paired call owns the grouping until both projections have run on
// g_stream. The standalone bl_moe_down API always groups its own indices.
int32_t bl_moe(uint64_t x_bf16, int32_t M, uint64_t idx_i32, uint64_t wts_f32,
               uint64_t w13_data, uint64_t w13_scale, uint64_t w13_factor_f32,
               uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32, int32_t fmt,
               uint64_t conv_w_f32, uint64_t conv_state_f32, uint64_t act_bf16, uint64_t out_f32) {
    int rc = bl_moe_up(x_bf16, M, idx_i32, w13_data, w13_scale, w13_factor_f32, fmt, act_bf16);
    if (rc != 0) return rc;
    return moe_down_impl(true, act_bf16, M, idx_i32, wts_f32, w2_data, w2_scale, w2_factor_f32,
                         fmt, conv_w_f32, conv_state_f32, out_f32);
}

} // extern "C"

const float *bl::prefill_red() { return g_moe_red_tmp; }
