#include "bl_api.h"
#include "bl_common.cuh"

namespace {

// ---- 1. Embed + RMSNorm ----
// Exact Inkling contract: look up BF16 embed[tok], RMSNorm (eps=1e-6) * embed_norm_w,
// round to BF16 then store FP32 (matching reference BF16 embedding output).
__global__ void embed_norm_kernel(const int64_t *tokens, int32_t M,
                                  const __nv_bfloat16 *embed, const float *norm_w,
                                  float *out) {
    int m = blockIdx.x;
    if (m >= M) return;
    int64_t tok = tokens[m];
    const __nv_bfloat16 *row = embed + tok * bl::H;
    float *dst = out + (int64_t)m * bl::H;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < bl::H; i += 256) {
        float v = __bfloat162float(row[i]);
        sq += v * v;
    }
    float total_sq = bl::block_sum<256>(sq);
    float inv_rms = rsqrtf(total_sq * (1.0f / (float)bl::H) + bl::EPS);

    for (int i = threadIdx.x; i < bl::H; i += 256) {
        float v = __bfloat162float(row[i]) * inv_rms * norm_w[i];
        dst[i] = bl::bf16_round(v);
    }
}

// ---- 2. Attention-residual mix, normalization and hidden taps ----
// One CTA per (token, query). Compute every residual's two reductions
// independently and publish all six warp totals at the same barrier. Keep
// the original 192-lane decomposition, FMA nesting and addition order.
__device__ __forceinline__ float dot4_acc(float4 a, float4 b, float s) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, s))));
}

__device__ __forceinline__ void write_bf4(__nv_bfloat16 *p, float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<__nv_bfloat162 *>(p)[0] = a;
    reinterpret_cast<__nv_bfloat162 *>(p)[1] = b;
}

template<int NB>
__global__ void __launch_bounds__(192)
mix_kernel(const uint64_t *__restrict__ blocks_arr, const float4 *__restrict__ base,
           const float4 *__restrict__ write, float4 *__restrict__ partial,
           const float4 *__restrict__ queries, const float4 *__restrict__ norm,
           __nv_bfloat16 *__restrict__ out_bf16, float4 *__restrict__ out_f32,
           __nv_bfloat16 *__restrict__ tap, int64_t stride, int M) {
    const int m = blockIdx.x, q = blockIdx.y, tid = threadIdx.x;
    const int wid = tid / 32, lane = tid % 32;
    constexpr int S = NB + 1, H4 = bl::H / 4;
    constexpr int V = H4 / 192;
    const int row = m * H4;
    const int out_row = (q * M + m) * H4;
    float4 v[S][V], query[V];
    __shared__ float2 sums[S][6];
    __shared__ float final_sq[6];

    #pragma unroll
    for (int k = 0; k < V; ++k) {
        int j = tid + 192 * k;
        float4 x = {0, 0, 0, 0};
        if (base) {
            float4 b = base[row + j];
            x.x += b.x; x.y += b.y; x.z += b.z; x.w += b.w;
        }
        if (write) {
            float4 w = write[row + j];
            x.x += w.x; x.y += w.y; x.z += w.z; x.w += w.w;
        }
        v[NB][k] = x;
        if (queries) query[k] = queries[q * H4 + j];
        if (q == 0 && partial) partial[row + j] = x;
        if (q == 0 && tap && stride > 0) write_bf4(tap + m * stride + 4 * j, x);
    }
    #pragma unroll
    for (int i = 0; i < NB; ++i) {
        const float4 *src = reinterpret_cast<const float4 *>(blocks_arr[i]) + row;
        #pragma unroll
        for (int k = 0; k < V; ++k) v[i][k] = src[tid + k * 192];
    }

    float4 result[V];
    if (NB == 0 && !queries) {
        #pragma unroll
        for (int k = 0; k < V; ++k) result[k] = v[0][k];
    } else {
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < V; ++k) {
                sq = dot4_acc(v[i][k], v[i][k], sq);
                dot = dot4_acc(query[k], v[i][k], dot);
            }
            float2 p = {bl::warp_sum(sq), bl::warp_sum(dot)};
            if (lane == 0) sums[i][wid] = p;
        }
        __syncthreads();

        float inv[S], weight[S];
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float sq = 0, dot = 0;
            #pragma unroll
            for (int w = 0; w < 6; ++w) {
                sq += sums[i][w].x;
                dot += sums[i][w].y;
            }
            inv[i] = rsqrtf(sq * (1.0f / bl::H) + bl::EPS);
            weight[i] = dot * inv[i] * bl::INV_SQRT_H;
        }
        float mx = weight[0];
        #pragma unroll
        for (int i = 1; i < S; ++i) mx = fmaxf(mx, weight[i]);
        float denom = 0;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            weight[i] = expf(weight[i] - mx);
            denom += weight[i];
        }
        float scale = 1.0f / denom;
        #pragma unroll
        for (int k = 0; k < V; ++k) {
            float4 r = {0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                float a = (weight[i] * scale) * inv[i];
                r.x = fmaf(a, v[i][k].x, r.x);
                r.y = fmaf(a, v[i][k].y, r.y);
                r.z = fmaf(a, v[i][k].z, r.z);
                r.w = fmaf(a, v[i][k].w, r.w);
            }
            result[k] = r;
        }
    }

    if (out_f32) {
        #pragma unroll
        for (int k = 0; k < V; ++k) out_f32[out_row + tid + k * 192] = result[k];
    }
    if (!out_bf16) return;
    float sq = 0;
    #pragma unroll
    for (int k = 0; k < V; ++k) sq = dot4_acc(result[k], result[k], sq);
    sq = bl::warp_sum(sq);
    if (lane == 0) final_sq[wid] = sq;
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int w = 0; w < 6; ++w) total += final_sq[w];
    float ir = rsqrtf(total * (1.0f / bl::H) + bl::EPS);
    #pragma unroll
    for (int k = 0; k < V; ++k) {
        int j = tid + k * 192;
        float4 nw = norm[q * H4 + j], x = result[k];
        float4 val = {x.x * ir * nw.x, x.y * ir * nw.y, x.z * ir * nw.z, x.w * ir * nw.w};
        write_bf4(out_bf16 + 4 * (out_row + j), val);
        if ((NB != 0 || queries) && q == 0 && tap && stride < 0) write_bf4(tap - m * stride + 4 * j, val);
    }
}

// ---- 3. Cross-Pass Message Gates (loop passes 2 & 3) — multi-CTA 170-SM parallel ----
// Scratch buffers are allocated once at MAX_PREFILL_M=1024 (96 MB total) and never freed,
// so CUDA Graphs captured for decode & prefill always keep valid device pointers.
static int32_t g_dense_scratch_cap = 0;
static float *g_mg_cat = nullptr;    // [3, M, 4608] bf16 prefill, f32 for M <= 8
static float *g_mg_gvec = nullptr;   // [3, 1024, 64] f32
static float *g_mg_gated = nullptr;  // [3, 1024, 2304] f32
static float *g_rtr_sig = nullptr;   // [1024, 128] f32
static float *g_rtr_sc = nullptr;    // [1024, 128] f32
static float *g_wo_tmp = nullptr;    // [1024, 2304] f32 (for M > 8 prefill wo + sconv)

static bool ensure_dense_scratch(int32_t need_m = 8) {
    if (need_m > bl::MAX_PREFILL_M) return false;
    if (g_dense_scratch_cap >= bl::MAX_PREFILL_M) return true;
    constexpr int32_t CAP = bl::MAX_PREFILL_M;
    if (cudaMalloc(&g_mg_cat,   (size_t)3 * CAP * (2 * bl::H) * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    if (cudaMalloc(&g_mg_gvec,  (size_t)3 * CAP * bl::GATE_RANK * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_mg_gated, (size_t)3 * CAP * bl::H * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_rtr_sig,  (size_t)CAP * bl::EXPERTS * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_rtr_sc,   (size_t)CAP * bl::EXPERTS * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_wo_tmp,   (size_t)CAP * bl::H * sizeof(float)) != cudaSuccess) return false;
    g_dense_scratch_cap = CAP;
    return true;
}

// K1: RMSNorm(h) and RMSNorm(msg) -> cat[g, m, 0..4607] (bf16-rounded f32)
__global__ void mg_norm_cat_kernel(const float *__restrict__ h_all, int32_t h_shared,
                                   const float *__restrict__ msg_all, int32_t G, int32_t M,
                                   float *__restrict__ cat_out) {
    int g = blockIdx.x, m = blockIdx.y;
    const float *hp = h_shared ? (h_all + (int64_t)m * bl::H)
                               : (h_all + ((int64_t)g * M + m) * bl::H);
    const float *mp = msg_all + ((int64_t)g * M + m) * bl::H;
    int base = (g * M + m) * (2 * bl::H);

    constexpr int ELEMS = bl::H / 256;
    float hv[ELEMS], mv[ELEMS];
    float hsq = 0.0f, msq = 0.0f;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        hv[k] = hp[c]; mv[k] = mp[c];
        hsq += hv[k] * hv[k]; msq += mv[k] * mv[k];
    }
    float ih = rsqrtf(bl::block_sum<256>(hsq) * (1.0f / (float)bl::H) + bl::EPS);
    float im = rsqrtf(bl::block_sum<256>(msq) * (1.0f / (float)bl::H) + bl::EPS);
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        if (M <= 8) {
            cat_out[base + c] = bl::bf16_round(hv[k] * ih);
            cat_out[base + bl::H + c] = bl::bf16_round(mv[k] * im);
        } else {
            auto dst = reinterpret_cast<__nv_bfloat16 *>(cat_out) + base;
            dst[c] = bl::to_bf16(hv[k] * ih);
            dst[bl::H + c] = bl::to_bf16(mv[k] * im);
        }
    }
}

// K2: g_vec[g, m, r] = bf16(w_down[g, r] @ cat[g, m]) — Grid (16, G, M) saturates 170 SMs; L2 caches w_down!
__global__ void mg_down_kernel(const float *__restrict__ cat_all, int32_t G, int32_t M,
                               const __nv_bfloat16 *__restrict__ w_down,
                               float *__restrict__ gvec_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + wid;
    int g = blockIdx.y;
    int m = blockIdx.z;
    if (r >= bl::GATE_RANK) return;

    const float *cp = cat_all + ((int64_t)g * M + m) * (2 * bl::H);
    const uint4 *wr4 = reinterpret_cast<const uint4 *>(
        w_down + ((int64_t)g * bl::GATE_RANK + r) * (2 * bl::H));
    float acc = 0.0f;
    #pragma unroll 18
    for (int blk = lane; blk < (2 * bl::H) / 8; blk += 32) {
        uint4 wp = __ldg(wr4 + blk);
        const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
        int c0 = blk * 8;
        float4 c_lo = *reinterpret_cast<const float4 *>(cp + c0);
        float4 c_hi = *reinterpret_cast<const float4 *>(cp + c0 + 4);
        acc = fmaf(__bfloat162float(wb[0]), c_lo.x, fmaf(__bfloat162float(wb[1]), c_lo.y,
              fmaf(__bfloat162float(wb[2]), c_lo.z, fmaf(__bfloat162float(wb[3]), c_lo.w, acc))));
        acc = fmaf(__bfloat162float(wb[4]), c_hi.x, fmaf(__bfloat162float(wb[5]), c_hi.y,
              fmaf(__bfloat162float(wb[6]), c_hi.z, fmaf(__bfloat162float(wb[7]), c_hi.w, acc))));
    }
    acc = bl::warp_sum(acc);
    if (lane == 0) gvec_out[((int64_t)g * M + m) * bl::GATE_RANK + r] = bl::bf16_round(acc);
}

// K3: gated[g, m, c] = (1 - tanh(w_forget @ g)) * h + tanh(w_gain @ g) * msg — tiled `m_tile` tokens/CTA!
__global__ void mg_apply_kernel(const float *__restrict__ h_all, int32_t h_shared,
                                const float *__restrict__ msg_all,
                                const float *__restrict__ gvec_all, int32_t G, int32_t M, int32_t m_tile,
                                const float *__restrict__ w_forget, const float *__restrict__ w_gain,
                                float *__restrict__ gated_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 8 + wid;
    int g = blockIdx.y;
    int m_beg = blockIdx.z * m_tile;
    int m_end = m_beg + m_tile;
    if (m_end > M) m_end = M;
    if (c >= bl::H || m_beg >= M) return;

    const float2 *wfr2 = reinterpret_cast<const float2 *>(w_forget + ((int64_t)g * bl::H + c) * bl::GATE_RANK);
    const float2 *wgr2 = reinterpret_cast<const float2 *>(w_gain   + ((int64_t)g * bl::H + c) * bl::GATE_RANK);
    float2 f2 = __ldg(wfr2 + lane);
    float2 g2 = __ldg(wgr2 + lane);

    for (int m = m_beg; m < m_end; ++m) {
        const float *gv = gvec_all + ((int64_t)g * M + m) * bl::GATE_RANK;
        float g_lo = gv[lane * 2 + 0];
        float g_hi = gv[lane * 2 + 1];
        float df = bl::warp_sum(fmaf(f2.x, g_lo, f2.y * g_hi));
        float dg = bl::warp_sum(fmaf(g2.x, g_lo, g2.y * g_hi));
        if (lane == 0) {
            const float *hp = h_shared ? (h_all + (int64_t)m * bl::H)
                                       : (h_all + ((int64_t)g * M + m) * bl::H);
            const float *mp = msg_all + ((int64_t)g * M + m) * bl::H;
            gated_out[((int64_t)g * M + m) * bl::H + c] = (1.0f - tanhf(df)) * hp[c] + tanhf(dg) * mp[c];
        }
    }
}

// K4: Final RMSNorm on gated -> out_bf16 / out_f32
__global__ void mg_final_norm_kernel(const float *__restrict__ gated_all, int32_t G, int32_t M,
                                     const float *__restrict__ norm_w,
                                     __nv_bfloat16 *__restrict__ out_bf16, float *__restrict__ out_f32) {
    int g = blockIdx.x, m = blockIdx.y;
    int64_t off = ((int64_t)g * M + m) * bl::H;
    const float *src = gated_all + off;
    constexpr int ELEMS = bl::H / 256;
    float gv[ELEMS];
    float gsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        gv[k] = src[c];
        gsq += gv[k] * gv[k];
    }
    if (out_f32) {
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) out_f32[off + threadIdx.x + k * 256] = gv[k];
    }
    if (out_bf16) {
        float inv_rms = rsqrtf(bl::block_sum<256>(gsq) * (1.0f / (float)bl::H) + bl::EPS);
        const float *nw = norm_w + (int64_t)g * bl::H;
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) {
            int c = threadIdx.x + k * 256;
            out_bf16[off + c] = bl::to_bf16(gv[k] * inv_rms * nw[c]);
        }
    }
}

// ---- 4. Multi-Segment Projection GEMM via Blackwell m16n8k16 Tensor Core MMA (BF16 or FP8) ----
// 6 warps/CTA (192 threads): each warp covers 384 K cols (3 iterations of 128 cols = 4 lanes x 32 cols)
// Uses 1-instruction `cvt.rn.bf16x2.e4m3x2` + `ld_stream256` L2 evict-first loads; 0-bit exact M=1..8!
__device__ __forceinline__ int seg_lookup(const int32_t *seg_info, int32_t num_segs, int row) {
    for (int s = 0; s < num_segs; ++s) {
        if (row >= seg_info[s * 3 + 0] && row < seg_info[s * 3 + 1]) return seg_info[s * 3 + 2];
    }
    return 0;
}

template <bool IS_FP8>
__global__ void __launch_bounds__(6 * 32)
proj_mma_kernel(const __nv_bfloat16 *__restrict__ xin, int32_t M,
                const void *__restrict__ w_data, const float *__restrict__ w_scale, int32_t R,
                const int32_t *__restrict__ seg_info, int32_t num_segs,
                float *__restrict__ out) {
    int r0 = blockIdx.x * 16;
    if (r0 >= R) return;
    int warp = threadIdx.x >> 5; // 0..5
    int lane = threadIdx.x & 31;
    int g = lane >> 2;           // 0..7
    int t = lane & 3;            // 0..3

    int ra = r0 + g;
    int rb = r0 + 8 + g;
    int in_a = (r0 < R) ? seg_lookup(seg_info, num_segs, r0) : 0;
    int in_b = (r0 + 8 < R) ? seg_lookup(seg_info, num_segs, r0 + 8) : in_a;

    uint64_t pol = bl::l2_evict_first();
    constexpr int ROW_BYTES = IS_FP8 ? bl::H : (bl::H * 2);
    const uint8_t *wa = static_cast<const uint8_t *>(w_data) + (int64_t)(ra < R ? ra : 0) * ROW_BYTES;
    const uint8_t *wb = static_cast<const uint8_t *>(w_data) + (int64_t)(rb < R ? rb : 0) * ROW_BYTES;

    auto run_pass = [&](int cur_in, bool use_a, bool use_b, float (&d)[4]) {
        const __nv_bfloat16 *x_base = xin + (int64_t)cur_in * M * bl::H;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int c = (warp * 3 + it) * 4 + t; // 32-col chunk (0..71)
            uint32_t a[16], b[16];
            if constexpr (IS_FP8) {
                uint4 pa0 = use_a ? bl::ld_stream256(wa + c * 32, pol)      : make_uint4(0,0,0,0);
                uint4 pa1 = use_a ? bl::ld_stream256(wa + c * 32 + 16, pol) : make_uint4(0,0,0,0);
                uint4 pb0 = use_b ? bl::ld_stream256(wb + c * 32, pol)      : make_uint4(0,0,0,0);
                uint4 pb1 = use_b ? bl::ld_stream256(wb + c * 32 + 16, pol) : make_uint4(0,0,0,0);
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
                    uint4 qa = use_a ? bl::ld_stream256(wa + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                    uint4 qb = use_b ? bl::ld_stream256(wb + c * 64 + v * 16, pol) : make_uint4(0,0,0,0);
                    a[4*v+0] = qa.x; a[4*v+1] = qa.y; a[4*v+2] = qa.z; a[4*v+3] = qa.w;
                    b[4*v+0] = qb.x; b[4*v+1] = qb.y; b[4*v+2] = qb.z; b[4*v+3] = qb.w;
                }
            }
            uint32_t xv[16];
            if (g < M) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(x_base + (int64_t)g * bl::H + c * 32);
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
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (in_a == in_b) {
        run_pass(in_a, ra < R, rb < R, d);
    } else {
        float da[4] = {0, 0, 0, 0}, db[4] = {0, 0, 0, 0};
        run_pass(in_a, ra < R, false, da);
        run_pass(in_b, false, rb < R, db);
        d[0] = da[0]; d[1] = da[1]; d[2] = db[2]; d[3] = db[3];
    }

    __shared__ float red[6][16][8];
    red[warp][g][2 * t + 0]     = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t + 0] = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        int ri = threadIdx.x >> 3; // 0..15
        int m = threadIdx.x & 7;   // 0..7
        int row = r0 + ri;
        if (m < M && row < R) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 6; ++w) s += red[w][ri][m];
            if constexpr (IS_FP8) s *= __ldg(w_scale + row);
            out[(int64_t)m * R + row] = bl::bf16_round(s);
        }
    }
}

// ---- 5. Attention Output Projection (wo: [2304, 3072]) + 4-Tap Depthwise sconv via Blackwell MMA ----
// 8 warps/CTA (256 threads): each warp covers 384 K cols (3 iterations of 128 cols) -> 3072 exact!
template <bool IS_FP8>
__global__ void __launch_bounds__(8 * 32)
proj_conv_mma_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M,
                     const void *__restrict__ w_data, const float *__restrict__ w_scale,
                     const float *__restrict__ conv_w, float *__restrict__ conv_state,
                     int32_t record_hist, float *__restrict__ out) {
    int c0 = blockIdx.x * 16;
    if (c0 >= bl::H) return;
    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int ra = c0 + g, rb = c0 + 8 + g;
    uint64_t pol = bl::l2_evict_first();
    constexpr int ROW_BYTES = IS_FP8 ? bl::Q_DIM : (bl::Q_DIM * 2);
    const uint8_t *wa = static_cast<const uint8_t *>(w_data) + (int64_t)ra * ROW_BYTES;
    const uint8_t *wb = static_cast<const uint8_t *>(w_data) + (int64_t)rb * ROW_BYTES;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int col = (warp * 3 + it) * 4 + t; // 32-col chunk (0..95)
        uint32_t a[16], b[16];
        if constexpr (IS_FP8) {
            uint4 pa0 = bl::ld_stream256(wa + col * 32, pol);
            uint4 pa1 = bl::ld_stream256(wa + col * 32 + 16, pol);
            uint4 pb0 = bl::ld_stream256(wb + col * 32, pol);
            uint4 pb1 = bl::ld_stream256(wb + col * 32 + 16, pol);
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
                uint4 qa = bl::ld_stream256(wa + col * 64 + v * 16, pol);
                uint4 qb = bl::ld_stream256(wb + col * 64 + v * 16, pol);
                a[4*v+0] = qa.x; a[4*v+1] = qa.y; a[4*v+2] = qa.z; a[4*v+3] = qa.w;
                b[4*v+0] = qb.x; b[4*v+1] = qb.y; b[4*v+2] = qb.z; b[4*v+3] = qb.w;
            }
        }
        uint32_t xv[16];
        if (g < M) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)g * bl::Q_DIM + col * 32);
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

    if (threadIdx.x < 16) {
        int ri = threadIdx.x;
        int c = c0 + ri;
        float sc = IS_FP8 ? __ldg(w_scale + c) : 1.0f;
        float ext[11];
        ext[0] = conv_state[0 * bl::H + c];
        ext[1] = conv_state[1 * bl::H + c];
        ext[2] = conv_state[2 * bl::H + c];
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += red[w][ri][m];
            ext[3 + m] = bl::bf16_round(s * sc);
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
}

// ---- 6. MoE Router (128 experts -> top-8 by sigmoid(logits) + bias) — Grid (16, M) saturates 170 SMs! ----
__global__ void router_dot_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M,
                                  const __nv_bfloat16 *__restrict__ w, const float *__restrict__ bias,
                                  float *__restrict__ sig_out, float *__restrict__ score_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + wid;
    int m = blockIdx.y;
    if (e >= bl::EXPERTS || m >= M) return;

    const uint4 *wr4 = reinterpret_cast<const uint4 *>(w + (int64_t)e * bl::H);
    const uint4 *xr4 = reinterpret_cast<const uint4 *>(x + (int64_t)m * bl::H);
    float acc = 0.0f;
    for (int blk = lane; blk < bl::H / 8; blk += 32) {
        uint4 wp = __ldg(wr4 + blk);
        uint4 xp = __ldg(xr4 + blk);
        const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
        const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
    }
    float logit = bl::warp_sum(acc);
    if (lane == 0) {
        float s = bl::sigmoidf_exact(logit);
        sig_out[m * bl::EXPERTS + e] = s;
        score_out[m * bl::EXPERTS + e] = s + bias[e];
    }
}

// Warp-parallel 128-thread top-8 selection (1 thread per expert, stable lower-id tie-break!)
__global__ void router_topk_kernel(const float *__restrict__ sig_in, const float *__restrict__ score_in,
                                   int32_t M, int32_t *__restrict__ out_idx, float *__restrict__ out_wts) {
    int m = blockIdx.x;
    int e = threadIdx.x; // 0..127
    if (m >= M || e >= bl::EXPERTS) return;

    float my_sc = score_in[m * bl::EXPERTS + e];
    float my_sig = sig_in[m * bl::EXPERTS + e];
    bool alive = true;

    int wid = e >> 5;
    int lane = e & 31;
    __shared__ float sw_sc[4];
    __shared__ int sw_id[4];
    __shared__ int s_chosen[bl::TOP_K];
    __shared__ float s_chosen_sig[bl::TOP_K];
    __shared__ int s_best_e;
    __shared__ float s_best_sig;

    for (int k = 0; k < bl::TOP_K; ++k) {
        float bv = alive ? my_sc : -1e38f;
        int bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sw_sc[wid] = bv; sw_id[wid] = bi; }
        __syncthreads();
        if (e == 0) {
            float gv = sw_sc[0];
            int gi = sw_id[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (sw_sc[w] > gv || (sw_sc[w] == gv && sw_id[w] < gi)) { gv = sw_sc[w]; gi = sw_id[w]; }
            }
            s_best_e = gi;
        }
        __syncthreads();
        if (e == s_best_e) {
            alive = false;
            s_best_sig = my_sig;
        }
        __syncthreads();
        if (e == 0) {
            s_chosen[k] = s_best_e;
            s_chosen_sig[k] = s_best_sig;
        }
        __syncthreads();
    }

    if (e < bl::TOP_K) {
        float sig_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < bl::TOP_K; ++k) sig_sum += s_chosen_sig[k];
        float inv_sum = bl::ROUTE_SCALE / (sig_sum + 1e-20f);
        out_idx[m * bl::TOP_K + e] = s_chosen[e];
        out_wts[m * bl::TOP_K + e] = s_chosen_sig[e] * inv_sum;
    }
}

// ---- 7. LM Head + Optional Softcap(30.0) via Blackwell m16n8k16 Tensor Core MMA ----
// 6 warps/CTA (192 threads): each warp covers 384 cols -> 2304 exact!
template <bool IS_FP8, bool APPLY_SOFTCAP>
__global__ void __launch_bounds__(6 * 32)
head_mma_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M,
                const void *__restrict__ w_data, const float *__restrict__ w_scale, int32_t vocab,
                float *__restrict__ out_logits) {
    int v0 = blockIdx.x * 16;
    if (v0 >= vocab) return;
    int warp = threadIdx.x >> 5; // 0..5
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int ra = v0 + g, rb = v0 + 8 + g;
    bool va = ra < vocab, vb = rb < vocab;
    uint64_t pol = bl::l2_evict_first();
    constexpr int ROW_BYTES = IS_FP8 ? bl::H : (bl::H * 2);
    const uint8_t *wa = static_cast<const uint8_t *>(w_data) + (int64_t)(va ? ra : 0) * ROW_BYTES;
    const uint8_t *wb = static_cast<const uint8_t *>(w_data) + (int64_t)(vb ? rb : 0) * ROW_BYTES;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int c = (warp * 3 + it) * 4 + t; // 32-col chunk (0..71)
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
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)g * bl::H + c * 32);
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

    __shared__ float red[6][16][8];
    red[warp][g][2 * t + 0]     = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t + 0] = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        int ri = threadIdx.x >> 3;
        int m = threadIdx.x & 7;
        int v = v0 + ri;
        if (m < M && v < vocab) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 6; ++w) s += red[w][ri][m];
            if constexpr (IS_FP8) s *= __ldg(w_scale + v);
            float dot = bl::bf16_round(s);
            out_logits[(int64_t)m * vocab + v] = APPLY_SOFTCAP ? bl::softcapf(dot, bl::LOGIT_SOFTCAP) : dot;
        }
    }
}

// ---- 8. Argmax ----
__global__ void argmax_kernel(const float *logits, int32_t M, int32_t vocab, int64_t *out_tok) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float *row = logits + (int64_t)m * vocab;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = sv[threadIdx.x + stride];
            int32_t oi = si[threadIdx.x + stride];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_tok[m] = (int64_t)si[0];
}

// ---- 9. Exact Target-Distribution Speculative Block Sampler (M=1..8, greedy or temp + top_p) ----
__device__ __forceinline__ uint64_t bl_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float bl_u01(uint64_t x) {
    uint32_t hi = static_cast<uint32_t>(bl_splitmix64(x) >> 40); // 24 random bits
    return static_cast<float>(hi) * (1.0f / 16777216.0f);        // [0, 1)
}

// The engine serializes all kernel pairs on g_stream. -1 marks an
// accepted candidate. Later rows never influence an earlier rejection.
__device__ int32_t sample_rows[8];

__device__ __forceinline__ float sample_sum(float *sv, float x) {
    int tid = threadIdx.x;
    sv[tid] = x;
    __syncthreads();
    #pragma unroll
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sv[tid] += sv[tid + stride];
        __syncthreads();
    }
    float total = sv[0];
    __syncthreads();
    return total;
}

__global__ void spec_sample_block_kernel(const float *__restrict__ logits, int32_t M, int32_t vocab,
                                         const int64_t *__restrict__ drafts,
                                         float temperature, float top_p, uint64_t rng_seed,
                                         const int64_t *verified) {
    int tid = threadIdx.x;
    if (verified && blockIdx.x >= *verified) {
        if (tid == 0) sample_rows[blockIdx.x] = -2;
        return;
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t s_stop;
    __shared__ float s_mx;
    __shared__ int32_t s_argmax;

    if (tid == 0) s_stop = 0;
    __syncthreads();

    bool greedy = (temperature <= 1e-6f);
    float inv_t = greedy ? 1.0f : (1.0f / temperature);
    float clamped_top_p = fminf(fmaxf(top_p, 1e-5f), 1.0f);

    const int s = blockIdx.x;
    const float *row = logits + (int64_t)s * vocab;

    // 1. Find row max and exact argmax (lower-id tie-break)
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sv[tid + stride]; int32_t oi = si[tid + stride];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) { s_mx = sv[0]; s_argmax = si[0]; }
    __syncthreads();
    float mx = s_mx;
    int32_t amax = s_argmax;

    if (greedy) {
        if (s < M - 1 && drafts != nullptr && drafts[s] == (int64_t)amax) {
            if (tid == 0) sample_rows[s] = -1;
            return;
        }
        if (tid == 0) {
            sample_rows[s] = amax;
        }
        return;
    }

    // Retain the original strided lane order, reduction tree, cutoff search,
    // and random draws. Once a lower bound is known, each lane may cache
    // all of its surviving candidates. Overflow just means another scan.
    constexpr int CAP = 32;
    __shared__ float kept[CAP][256];
    float lo = mx - 20.0f * temperature, hi = mx;
    const bool truncate = clamped_top_p < 0.9999f;
    int count = 0;
    bool uniform = true;
    float lsum = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        uniform &= v == mx;
        lsum += expf((v - mx) * inv_t);
        if (truncate && v >= lo) {
            if (count < CAP) kept[count][tid] = v;
            ++count;
        }
    }
    float z_all = sample_sum(sv, lsum);
    float thr = -1e38f, z_nuc = z_all;
    // A tie over the entire vocabulary retains every ID for any top-p.
    if (truncate && !__syncthreads_and(uniform)) {
        for (int it = 0; it < 18; ++it) {
            float mid = 0.5f * (lo + hi);
            float ms = 0;
            if (count <= CAP) {
                for (int i = 0; i < count; ++i) {
                    float v = kept[i][tid];
                    if (v >= mid) ms += expf((v - mx) * inv_t);
                }
            } else {
                count = 0;
                for (int i = tid; i < vocab; i += 256) {
                    float v = row[i];
                    if (v >= lo) {
                        if (count < CAP) kept[count][tid] = v;
                        ++count;
                    }
                    if (v >= mid) ms += expf((v - mx) * inv_t);
                }
            }
            float mass = sample_sum(sv, ms) / z_all;
            if (mass > clamped_top_p) lo = mid; else hi = mid;
        }
        thr = lo;
        float ns = 0;
        if (count <= CAP) {
            for (int i = 0; i < count; ++i) {
                float v = kept[i][tid];
                if (v >= thr) ns += expf((v - mx) * inv_t);
            }
        } else {
            for (int i = tid; i < vocab; i += 256) {
                float v = row[i];
                if (v >= thr) ns += expf((v - mx) * inv_t);
            }
        }
        z_nuc = sample_sum(sv, ns);
    }
    // 4. Speculative acceptance test for slots s < M - 1: accept draft d with prob p(d)
    int32_t exclude = -1;
    if (s < M - 1 && drafts != nullptr) {
        if (tid == 0) {
            int64_t d64 = drafts[s];
            float p_d = 0.0f;
            if (d64 >= 0 && d64 < vocab) {
                float ld = row[d64];
                if (ld >= thr && z_nuc > 0.0f) p_d = expf((ld - mx) * inv_t) / z_nuc;
            }
            float u_acc = bl_u01(rng_seed ^ ((uint64_t)(s + 1) * 0x9e3779b97f4a7c15ULL));
            s_stop = (u_acc < p_d) ? 0 : 1;
        }
        __syncthreads();
        if (s_stop == 0) {
            if (tid == 0) sample_rows[s] = -1;
            return;
        }
        exclude = (int32_t)drafts[s];
    }

    // 5. Sample exact target (or residual p'(v) = p(v)/(1-p(d)) for v != exclude) via Gumbel-Max!
    float g_best = -1e38f;
    int32_t g_idx = -1;
    uint64_t slot_salt = rng_seed ^ ((uint64_t)(s + 17) * 0xbf58476d1ce4e5b9ULL);
    for (int i = tid; i < vocab; i += 256) {
        if (i == exclude) continue;
        float v = row[i];
        if (v < thr) continue;
        float u = bl_u01(slot_salt ^ ((uint64_t)i * 0x94d049bb133111ebULL));
        u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
        float g = -logf(-logf(u));
        float sc = (v - mx) * inv_t + g;
        if (sc > g_best) { g_best = sc; g_idx = i; }
    }
    sv[tid] = g_best; si[tid] = g_idx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sv[tid + stride]; int32_t oi = si[tid + stride];
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        sample_rows[s] = si[0] >= 0 ? si[0] : amax;
    }
    return;
}

__global__ void finish_sample_kernel(int M, int32_t *accepted, int64_t *bonus) {
    int s = 0;
    while (s < M - 1 && sample_rows[s] == -1) ++s;
    *accepted = s;
    *bonus = sample_rows[s];
}

// ---- 10. High-Throughput Prefill Tiled Blackwell MMA GEMMs (M > 8, up to M=1024!) ----
template <bool IS_FP8, int K>
__global__ void __launch_bounds__(256)
dense_prefill_mma_kernel(const __nv_bfloat16 *__restrict__ xin, int32_t M,
                         const void *__restrict__ w_data, const float *__restrict__ w_scale, int32_t R,
                         const int32_t *__restrict__ seg_info, int32_t num_segs,
                         float *__restrict__ out) {
    int r0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 32;
    if (r0 >= R || m0 >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wr = warp >> 1;    // 0..3 (row warp: 16 rows)
    int wt = warp & 1;     // 0..1 (tok warp: 16 tokens = 2 x m16n8k16)
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3

    // Determine which input slabs (0..2) are used by rows [r0 .. min(r0+64, R)-1].
    // Scan seg_info directly so sandwiched segments (e.g. k_dyn [8600..8632) inside [8576..8640)) are never missed!
    int in_mask = 1;
    bool straddles = false;
    if (num_segs > 0) {
        int r_end = (r0 + 64 < R) ? (r0 + 64) : R;
        in_mask = 0;
        for (int s = 0; s < num_segs; ++s) {
            int sb = seg_info[s * 3 + 0];
            int se = seg_info[s * 3 + 1];
            if (se > r0 && sb < r_end) {
                in_mask |= (1 << seg_info[s * 3 + 2]);
            }
        }
        straddles = (__popc(in_mask) > 1);
    }

    __shared__ __align__(16) uint32_t sW[64 * 36];
    __shared__ __align__(16) uint32_t sX[32 * 36];

    int row_load = tid >> 2;   // 0..63
    int w_chk4   = tid & 3;    // 0..3 (16 BF16 = 8 uint32_t per thread)
    int tok_load = tid >> 3;   // 0..31
    int x_chk8   = tid & 7;    // 0..7 (8 BF16 = 4 uint32_t per thread)
    int g_row = r0 + row_load;
    int g_tok = m0 + tok_load;
    int row_bytes = IS_FP8 ? K : (K * 2);
    const uint8_t *w_row_ptr = static_cast<const uint8_t *>(w_data) + (int64_t)(g_row < R ? g_row : 0) * row_bytes;
    int my_row_in = (straddles && g_row < R) ? seg_lookup(seg_info, num_segs, g_row) : 0;

    int ra = r0 + wr * 16 + g;
    int rb = ra + 8;
    int ra_in = (straddles && ra < R) ? seg_lookup(seg_info, num_segs, ra) : 0;
    int rb_in = (straddles && rb < R) ? seg_lookup(seg_info, num_segs, rb) : 0;

    for (int cur_in = 0; cur_in < 3; ++cur_in) {
        if ((in_mask & (1 << cur_in)) == 0) continue;
        const __nv_bfloat16 *x_base = xin + (int64_t)cur_in * M * K;
        bool valid_w = (g_row < R) && (!straddles || my_row_in == cur_in);

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4 wp = {}, wp1 = {}, xp = {};
        auto prefetch = [&](int k) {
            if (valid_w) {
                if constexpr (IS_FP8) {
                    wp = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + k + w_chk4 * 16));
                } else {
                    const auto *src = reinterpret_cast<const uint4 *>(w_row_ptr + (k + w_chk4 * 16) * 2);
                    wp = __ldg(src);
                    wp1 = __ldg(src + 1);
                }
            }
            if (g_tok < M) {
                xp = __ldg(reinterpret_cast<const uint4 *>(x_base + (int64_t)g_tok * K + k + x_chk8 * 8));
            }
        };
        int load = (lane & 15) * 36 + (lane >> 4) * 4;
        prefetch(0);
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 64) {
            auto dst = reinterpret_cast<uint4 *>(sW + row_load * 36 + w_chk4 * 8);
            if constexpr (IS_FP8) {
                const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
                uint32_t u[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u[2 * j] = bl::e4m3x2_to_bf16x2(words[j]);
                    u[2 * j + 1] = bl::e4m3x2_to_bf16x2(words[j] >> 16);
                }
                dst[0] = make_uint4(u[0], u[1], u[2], u[3]);
                dst[1] = make_uint4(u[4], u[5], u[6], u[7]);
            } else {
                dst[0] = wp;
                dst[1] = wp1;
            }
            *reinterpret_cast<uint4 *>(sX + tok_load * 36 + x_chk8 * 4) = xp;
            if (k0 + 64 < K) prefetch(k0 + 64);
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                uint4 a = bl::ldmatrix_x4(sW + wr * 16 * 36 + load + kk);
                uint4 b = bl::ldmatrix_x4(sX + wt * 16 * 36 + load + kk);
                bl::mma_bf16_m16n8k16(d0, a.x, a.y, a.z, a.w, b.x, b.z);
                bl::mma_bf16_m16n8k16(d1, a.x, a.y, a.z, a.w, b.y, b.w);
            }
            __syncthreads();
        }

        bool write_a = (ra < R) && (!straddles || ra_in == cur_in);
        bool write_b = (rb < R) && (!straddles || rb_in == cur_in);
        float sca = (IS_FP8 && write_a) ? __ldg(w_scale + ra) : 1.0f;
        float scb = (IS_FP8 && write_b) ? __ldg(w_scale + rb) : 1.0f;

        int ma0 = m0 + wt * 16 + 2 * t;
        int ma1 = ma0 + 1;
        int mb0 = ma0 + 8;
        int mb1 = mb0 + 1;
        if (write_a) {
            if (ma0 < M) out[(int64_t)ma0 * R + ra] = bl::bf16_round(d0[0] * sca);
            if (ma1 < M) out[(int64_t)ma1 * R + ra] = bl::bf16_round(d0[1] * sca);
            if (mb0 < M) out[(int64_t)mb0 * R + ra] = bl::bf16_round(d1[0] * sca);
            if (mb1 < M) out[(int64_t)mb1 * R + ra] = bl::bf16_round(d1[1] * sca);
        }
        if (write_b) {
            if (ma0 < M) out[(int64_t)ma0 * R + rb] = bl::bf16_round(d0[2] * scb);
            if (ma1 < M) out[(int64_t)ma1 * R + rb] = bl::bf16_round(d0[3] * scb);
            if (mb0 < M) out[(int64_t)mb0 * R + rb] = bl::bf16_round(d1[2] * scb);
            if (mb1 < M) out[(int64_t)mb1 * R + rb] = bl::bf16_round(d1[3] * scb);
        }
    }
}

// The normalized message input is already BF16. Keep it packed for
// prefill and preserve the original 16-element MMA accumulation order.
__global__ void mg_down_prefill_mma_kernel(const float *__restrict__ cat_all, int32_t G, int32_t M,
                                            const __nv_bfloat16 *__restrict__ w_down,
                                            float *__restrict__ gvec_out) {
    constexpr int K = 2 * bl::H;
    int r0 = blockIdx.x * 16, g_idx = blockIdx.y, m0 = blockIdx.z * 32;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    const auto *w = w_down + (g_idx * bl::GATE_RANK + r0) * K;
    const auto *x = reinterpret_cast<const __nv_bfloat16 *>(cat_all) + (g_idx * M + m0) * K;
    float d[4] = {};
    constexpr int TILE = 128, LD = TILE / 2 + 4;
    constexpr int WIDTH = TILE / 8;
    __shared__ __align__(16) uint32_t storage[2][(16 + 32) * LD];
    auto stage = [&](int k0, int slot) {
        #pragma unroll
        for (int e = tid; e < (16 + 32) * WIDTH; e += 32 * 4) {
            int row = e / WIDTH, c = e % WIDTH;
            bool valid = row < 16 || m0 + (row - 16) < M;
            auto ptr = row < 16 ? w + row * K : x + (valid ? row - 16 : 0) * K;
            auto dst = storage[slot] + row * LD + c * 4;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                            "l"(ptr + k0 + c * 8), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int slot = (k0 / TILE) & 1;
        if (k0 + TILE < K) {
            stage(k0 + TILE, slot ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE / 2; k += 8) {
            uint4 a = bl::ldmatrix_x4(storage[slot] + (lane & 15) * LD + (lane >> 4) * 4 + k);
            const auto *b = storage[slot] + (16 + 8 * warp + g) * LD + k + t;
            bl::mma_bf16_m16n8k16(d, a.x, a.y, a.z, a.w, b[0], b[4]);
        }
        __syncthreads();
    }

    int ra = r0 + g;
    int rb = ra + 8;
    int ma0 = m0 + warp * 8 + 2 * t;
    int ma1 = ma0 + 1;
    if (ma0 < M) {
        gvec_out[((int64_t)g_idx * M + ma0) * bl::GATE_RANK + ra] = bl::bf16_round(d[0]);
        gvec_out[((int64_t)g_idx * M + ma0) * bl::GATE_RANK + rb] = bl::bf16_round(d[2]);
    }
    if (ma1 < M) {
        gvec_out[((int64_t)g_idx * M + ma1) * bl::GATE_RANK + ra] = bl::bf16_round(d[1]);
        gvec_out[((int64_t)g_idx * M + ma1) * bl::GATE_RANK + rb] = bl::bf16_round(d[3]);
    }
}

// Prefill Blackwell TF32 MMA mg_apply: [G, H, 64] f32 @ [G, M, 64]^T f32 (10-bit TF32 precision, ONE K=64 tile!)
// Grid: (H/64 = 36, G, (M+31)/32), Block: 256 threads -> preserves FP32 message-gate precision at Tensor Core speed!
__global__ void __launch_bounds__(256)
mg_apply_prefill_mma_kernel(const float *__restrict__ h_all, int32_t h_shared,
                            const float *__restrict__ msg_all,
                            const float *__restrict__ gvec_all, int32_t G, int32_t M,
                            const float *__restrict__ w_forget, const float *__restrict__ w_gain,
                            float *__restrict__ gated_out) {
    int c0 = blockIdx.x * 64;
    int g_idx = blockIdx.y;
    int m0 = blockIdx.z * 32;
    if (c0 >= bl::H || g_idx >= G || m0 >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wr = warp >> 1;    // 0..3 (16 rows)
    int wt = warp & 1;     // 0..1 (16 tokens)
    int g = lane >> 2;
    int t = lane & 3;

    // 26.1 KB smem total (reuses sW for forget then gain; stride 68 eliminates bank conflicts!)
    __shared__ uint32_t sW[64 * 68];
    __shared__ uint32_t sG[32 * 68];

    int row_load = tid >> 2; // 0..63
    int w_chk4   = tid & 3;  // 0..3 (16 floats -> 16 tf32 u32)
    int tok_load = tid >> 3; // 0..31
    int g_chk8   = tid & 7;  // 0..7 (8 floats -> 8 tf32 u32)

    // Load sG[32][64] ONCE as TF32
    uint32_t *sg_dst = sG + tok_load * 68 + g_chk8 * 8;
    int gm = m0 + tok_load;
    if (gm < M) {
        const float4 *gp = reinterpret_cast<const float4 *>(gvec_all + ((int64_t)g_idx * M + gm) * bl::GATE_RANK + g_chk8 * 8);
        float4 f0 = __ldg(gp + 0), f1 = __ldg(gp + 1);
        sg_dst[0] = bl::f32_to_tf32(f0.x); sg_dst[1] = bl::f32_to_tf32(f0.y);
        sg_dst[2] = bl::f32_to_tf32(f0.z); sg_dst[3] = bl::f32_to_tf32(f0.w);
        sg_dst[4] = bl::f32_to_tf32(f1.x); sg_dst[5] = bl::f32_to_tf32(f1.y);
        sg_dst[6] = bl::f32_to_tf32(f1.z); sg_dst[7] = bl::f32_to_tf32(f1.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sg_dst[i] = 0;
    }

    auto load_w_tf32 = [&](const float *w_src) {
        uint32_t *sw_dst = sW + row_load * 68 + w_chk4 * 16;
        const float4 *wp = reinterpret_cast<const float4 *>(
            w_src + ((int64_t)g_idx * bl::H + (c0 + row_load)) * bl::GATE_RANK + w_chk4 * 16);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float4 fv = __ldg(wp + v);
            sw_dst[4 * v + 0] = bl::f32_to_tf32(fv.x);
            sw_dst[4 * v + 1] = bl::f32_to_tf32(fv.y);
            sw_dst[4 * v + 2] = bl::f32_to_tf32(fv.z);
            sw_dst[4 * v + 3] = bl::f32_to_tf32(fv.w);
        }
    };

    const uint32_t *wa_sm = sW + (wr * 16 + g) * 68;
    const uint32_t *wb_sm = sW + (wr * 16 + 8 + g) * 68;
    const uint32_t *g0_sm = sG + (wt * 16 + g) * 68;
    const uint32_t *g1_sm = sG + (wt * 16 + 8 + g) * 68;

    // Pass 1: df = w_forget @ g_vec (8 x m16n8k8 = K=64 exact!)
    load_w_tf32(w_forget);
    __syncthreads();
    float df0[4] = {0,0,0,0}, df1[4] = {0,0,0,0};
    #pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
        uint32_t a0 = wa_sm[kk + t], a1 = wb_sm[kk + t], a2 = wa_sm[kk + 4 + t], a3 = wb_sm[kk + 4 + t];
        bl::mma_tf32_m16n8k8(df0, a0, a1, a2, a3, g0_sm[kk + t], g0_sm[kk + 4 + t]);
        bl::mma_tf32_m16n8k8(df1, a0, a1, a2, a3, g1_sm[kk + t], g1_sm[kk + 4 + t]);
    }
    __syncthreads();

    // Pass 2: dg = w_gain @ g_vec
    load_w_tf32(w_gain);
    __syncthreads();
    float dg0[4] = {0,0,0,0}, dg1[4] = {0,0,0,0};
    #pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
        uint32_t a0 = wa_sm[kk + t], a1 = wb_sm[kk + t], a2 = wa_sm[kk + 4 + t], a3 = wb_sm[kk + 4 + t];
        bl::mma_tf32_m16n8k8(dg0, a0, a1, a2, a3, g0_sm[kk + t], g0_sm[kk + 4 + t]);
        bl::mma_tf32_m16n8k8(dg1, a0, a1, a2, a3, g1_sm[kk + t], g1_sm[kk + 4 + t]);
    }

    int ca = c0 + wr * 16 + g;
    int cb = ca + 8;
    auto write_tok = [&](int tm, float fa, float ga, float fb, float gb) {
        if (tm >= M) return;
        const float *hp = h_shared ? (h_all + (int64_t)tm * bl::H)
                                   : (h_all + ((int64_t)g_idx * M + tm) * bl::H);
        const float *mp = msg_all + ((int64_t)g_idx * M + tm) * bl::H;
        float *dst = gated_out + ((int64_t)g_idx * M + tm) * bl::H;
        dst[ca] = (1.0f - tanhf(fa)) * hp[ca] + tanhf(ga) * mp[ca];
        dst[cb] = (1.0f - tanhf(fb)) * hp[cb] + tanhf(gb) * mp[cb];
    };
    int ma0 = m0 + wt * 16 + 2 * t;
    write_tok(ma0,     df0[0], dg0[0], df0[2], dg0[2]);
    write_tok(ma0 + 1, df0[1], dg0[1], df0[3], dg0[3]);
    write_tok(ma0 + 8, df1[0], dg1[0], df1[2], dg1[2]);
    write_tok(ma0 + 9, df1[1], dg1[1], df1[3], dg1[3]);
}

// Prefill Blackwell MMA GEMM for router_dot: [M, 2304] @ [128, 2304]^T + sigmoid + bias!
// Grid: (EXPERTS/16 = 8, (M+31)/32), Block: 128 threads -> 32x weight reuse vs scalar!
__global__ void __launch_bounds__(128)
router_dot_prefill_mma_kernel(const __nv_bfloat16 *__restrict__ x, int32_t M,
                              const __nv_bfloat16 *__restrict__ w, const float *__restrict__ bias,
                              float *__restrict__ sig_out, float *__restrict__ sc_out) {
    int e0 = blockIdx.x * 16;
    int m0 = blockIdx.y * 32;
    if (e0 >= bl::EXPERTS || m0 >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5; // 0..3 (8 tokens/warp)
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    __shared__ uint32_t sW[16 * 36];
    __shared__ uint32_t sX[32 * 36];

    int wr_ld = tid >> 3; // 0..15
    int wc_ld = tid & 7;  // 0..7 (8 BF16)
    int xr_ld = tid >> 2; // 0..31
    int xc_ld = tid & 3;  // 0..3 (16 BF16 = 2 uint4)

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < bl::H; k0 += 64) {
        uint32_t *sw_dst = sW + wr_ld * 36 + wc_ld * 4;
        uint4 qw = __ldg(reinterpret_cast<const uint4 *>(w + (int64_t)(e0 + wr_ld) * bl::H + k0 + wc_ld * 8));
        sw_dst[0] = qw.x; sw_dst[1] = qw.y; sw_dst[2] = qw.z; sw_dst[3] = qw.w;

        uint32_t *sx_dst = sX + xr_ld * 36 + xc_ld * 8;
        int gm = m0 + xr_ld;
        if (gm < M) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)gm * bl::H + k0 + xc_ld * 16);
            uint4 q0 = __ldg(xp + 0), q1 = __ldg(xp + 1);
            sx_dst[0] = q0.x; sx_dst[1] = q0.y; sx_dst[2] = q0.z; sx_dst[3] = q0.w;
            sx_dst[4] = q1.x; sx_dst[5] = q1.y; sx_dst[6] = q1.z; sx_dst[7] = q1.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sx_dst[j] = 0;
        }
        __syncthreads();

        const uint32_t *wa_sm = sW + g * 36;
        const uint32_t *wb_sm = sW + (g + 8) * 36;
        const uint32_t *xb_sm = sX + (warp * 8 + g) * 36;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            bl::mma_bf16_m16n8k16(d,
                wa_sm[kk + t], wb_sm[kk + t], wa_sm[kk + 4 + t], wb_sm[kk + 4 + t],
                xb_sm[kk + t], xb_sm[kk + 4 + t]);
        }
        __syncthreads();
    }

    int ea = e0 + g;
    int eb = ea + 8;
    float ba = __ldg(bias + ea);
    float bb = __ldg(bias + eb);
    int ma0 = m0 + warp * 8 + 2 * t;
    int ma1 = ma0 + 1;
    if (ma0 < M) {
        float sa = bl::sigmoidf_exact(d[0]), sb = bl::sigmoidf_exact(d[2]);
        sig_out[ma0 * bl::EXPERTS + ea] = sa; sc_out[ma0 * bl::EXPERTS + ea] = sa + ba;
        sig_out[ma0 * bl::EXPERTS + eb] = sb; sc_out[ma0 * bl::EXPERTS + eb] = sb + bb;
    }
    if (ma1 < M) {
        float sa = bl::sigmoidf_exact(d[1]), sb = bl::sigmoidf_exact(d[3]);
        sig_out[ma1 * bl::EXPERTS + ea] = sa; sc_out[ma1 * bl::EXPERTS + ea] = sa + ba;
        sig_out[ma1 * bl::EXPERTS + eb] = sb; sc_out[ma1 * bl::EXPERTS + eb] = sb + bb;
    }
}

// 100% parallel 4-tap causal FIR sconv across ALL (H/256, M) = 4,608 CTAs -> zero recurrence!
__global__ void sconv_parallel_kernel(const float *__restrict__ y_in, int32_t M,
                                      const float *__restrict__ conv_w,
                                      const float *__restrict__ conv_state,
                                      float *__restrict__ out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int m = blockIdx.y;
    if (c >= bl::H || m >= M) return;
    float e0 = (m >= 3) ? y_in[(int64_t)(m - 3) * bl::H + c] : conv_state[m * bl::H + c];
    float e1 = (m >= 2) ? y_in[(int64_t)(m - 2) * bl::H + c] : conv_state[(m + 1) * bl::H + c];
    float e2 = (m >= 1) ? y_in[(int64_t)(m - 1) * bl::H + c] : conv_state[(m + 2) * bl::H + c];
    float e3 = y_in[(int64_t)m * bl::H + c];
    float cv = __ldg(conv_w + c * 4 + 0) * e0 + __ldg(conv_w + c * 4 + 1) * e1
             + __ldg(conv_w + c * 4 + 2) * e2 + __ldg(conv_w + c * 4 + 3) * e3;
    out[(int64_t)m * bl::H + c] = (cv + e3) * bl::INV_SQRT5;
}

__global__ void sconv_state_update_kernel(const float *__restrict__ y_in, int32_t M,
                                          float *__restrict__ conv_state, const int64_t *cursor) {
    M = bl::live_rows(M, cursor);
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= bl::H) return;
    conv_state[0 * bl::H + c] = y_in[(int64_t)(M - 3) * bl::H + c];
    conv_state[1 * bl::H + c] = y_in[(int64_t)(M - 2) * bl::H + c];
    conv_state[2 * bl::H + c] = y_in[(int64_t)(M - 1) * bl::H + c];
}

} // namespace

extern "C" {

int32_t bl_embed_norm(uint64_t token_i64, int32_t M,
                      uint64_t embed_bf16, uint64_t norm_w_f32,
                      uint64_t out_f32) {
    if (M <= 0) return -1;
    embed_norm_kernel<<<M, 256, 0, bl::g_stream>>>(
        bl::as_t<const int64_t>(token_i64), M,
        bl::as_t<const __nv_bfloat16>(embed_bf16),
        bl::as_t<const float>(norm_w_f32),
        bl::as_t<float>(out_f32));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_mix(uint64_t blocks_dptr_arr, int32_t nblocks,
               uint64_t base_f32, uint64_t write_f32,
               uint64_t partial_out_f32,
               uint64_t queries_f32, int32_t Q,
               uint64_t norm_w_f32,
               uint64_t out_bf16, uint64_t out_f32,
               uint64_t tap_bf16, int64_t tap_stride,
               int32_t M) {
    if (M <= 0 || nblocks < 0 || nblocks > 5 || Q < 1 || Q > 4) return -1;
    if (!queries_f32 && (nblocks != 0 || Q != 1)) return -1;
    auto run = [&]<int N>() {
        mix_kernel<N><<<dim3(M, Q), 192, 0, bl::g_stream>>>(
            bl::as_t<const uint64_t>(blocks_dptr_arr),
            bl::as_t<const float4>(base_f32), bl::as_t<const float4>(write_f32),
            bl::as_t<float4>(partial_out_f32), bl::as_t<const float4>(queries_f32),
            bl::as_t<const float4>(norm_w_f32), bl::as_t<__nv_bfloat16>(out_bf16),
            bl::as_t<float4>(out_f32), bl::as_t<__nv_bfloat16>(tap_bf16), tap_stride, M);
    };
    switch (nblocks) {
        case 0: run.operator()<0>(); break;
        case 1: run.operator()<1>(); break;
        case 2: run.operator()<2>(); break;
        case 3: run.operator()<3>(); break;
        case 4: run.operator()<4>(); break;
        case 5: run.operator()<5>(); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_message_gates(uint64_t h_f32, int32_t h_shared,
                         uint64_t msg_f32, int32_t G, int32_t M,
                         uint64_t w_down_bf16, uint64_t w_forget_f32, uint64_t w_gain_f32,
                         uint64_t norm_w_f32,
                         uint64_t out_bf16, uint64_t out_f32) {
    if (G <= 0 || G > 3 || M <= 0) return -1;
    if (!ensure_dense_scratch(M)) return -3;
    mg_norm_cat_kernel<<<dim3(G, M), 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(h_f32), h_shared, bl::as_t<const float>(msg_f32), G, M, g_mg_cat);
    if (M <= 8) {
        mg_down_kernel<<<dim3(bl::GATE_RANK / 4, G, M), 128, 0, bl::g_stream>>>(
            g_mg_cat, G, M, bl::as_t<const __nv_bfloat16>(w_down_bf16), g_mg_gvec);
        mg_apply_kernel<<<dim3(bl::H / 8, G, 1), 256, 0, bl::g_stream>>>(
            bl::as_t<const float>(h_f32), h_shared, bl::as_t<const float>(msg_f32),
            g_mg_gvec, G, M, 8,
            bl::as_t<const float>(w_forget_f32), bl::as_t<const float>(w_gain_f32), g_mg_gated);
    } else {
        mg_down_prefill_mma_kernel<<<dim3(bl::GATE_RANK / 16, G, (M + 31) / 32), 128, 0, bl::g_stream>>>(
            g_mg_cat, G, M, bl::as_t<const __nv_bfloat16>(w_down_bf16), g_mg_gvec);
        mg_apply_prefill_mma_kernel<<<dim3(bl::H / 64, G, (M + 31) / 32), 256, 0, bl::g_stream>>>(
            bl::as_t<const float>(h_f32), h_shared, bl::as_t<const float>(msg_f32),
            g_mg_gvec, G, M,
            bl::as_t<const float>(w_forget_f32), bl::as_t<const float>(w_gain_f32), g_mg_gated);
    }
    mg_final_norm_kernel<<<dim3(G, M), 256, 0, bl::g_stream>>>(
        g_mg_gated, G, M, bl::as_t<const float>(norm_w_f32),
        bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_proj(uint64_t xin_bf16, int32_t M,
                uint64_t w_data, uint64_t w_scale_f32, int32_t R,
                uint64_t seg_info_i32, int32_t num_segs,
                uint64_t out_f32) {
    if (M <= 0 || R <= 0) return -1;
    if (M <= 8) {
        int blocks = (R + 15) / 16;
        if (w_scale_f32 != 0) {
            proj_mma_kernel<true><<<blocks, 6 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(xin_bf16), M,
                bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), R,
                bl::as_t<const int32_t>(seg_info_i32), num_segs,
                bl::as_t<float>(out_f32));
        } else {
            proj_mma_kernel<false><<<blocks, 6 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(xin_bf16), M,
                bl::as_ptr(w_data), nullptr, R,
                bl::as_t<const int32_t>(seg_info_i32), num_segs,
                bl::as_t<float>(out_f32));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    dim3 grid((R + 63) / 64, (M + 31) / 32);
    if (w_scale_f32 != 0) {
        dense_prefill_mma_kernel<true, bl::H><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(xin_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), R,
            bl::as_t<const int32_t>(seg_info_i32), num_segs,
            bl::as_t<float>(out_f32));
    } else {
        dense_prefill_mma_kernel<false, bl::H><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(xin_bf16), M,
            bl::as_ptr(w_data), nullptr, R,
            bl::as_t<const int32_t>(seg_info_i32), num_segs,
            bl::as_t<float>(out_f32));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_proj_conv(uint64_t x_bf16, int32_t M,
                     uint64_t w_data, uint64_t w_scale_f32,
                     uint64_t conv_w_f32, uint64_t conv_state_f32,
                     uint64_t out_f32) {
    if (M <= 0) return -1;
    if (M <= 8) {
        int blocks = (bl::H + 15) / 16;
        if (w_scale_f32 != 0) {
            proj_conv_mma_kernel<true><<<blocks, 8 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M,
                bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32),
                bl::as_t<const float>(conv_w_f32), bl::as_t<float>(conv_state_f32),
                bl::g_spec_record,
                bl::as_t<float>(out_f32));
        } else {
            proj_conv_mma_kernel<false><<<blocks, 8 * 32, 0, bl::g_stream>>>(
                bl::as_t<const __nv_bfloat16>(x_bf16), M,
                bl::as_ptr(w_data), nullptr,
                bl::as_t<const float>(conv_w_f32), bl::as_t<float>(conv_state_f32),
                bl::g_spec_record,
                bl::as_t<float>(out_f32));
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    if (!ensure_dense_scratch(M)) return -3;
    dim3 grid((bl::H + 63) / 64, (M + 31) / 32);
    if (w_scale_f32 != 0) {
        dense_prefill_mma_kernel<true, bl::Q_DIM><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), bl::H,
            nullptr, 0, g_wo_tmp);
    } else {
        dense_prefill_mma_kernel<false, bl::Q_DIM><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), nullptr, bl::H,
            nullptr, 0, g_wo_tmp);
    }
    sconv_parallel_kernel<<<dim3(bl::H / 256, M), 256, 0, bl::g_stream>>>(
        g_wo_tmp, M, bl::as_t<const float>(conv_w_f32),
        bl::as_t<const float>(conv_state_f32), bl::as_t<float>(out_f32));
    sconv_state_update_kernel<<<bl::H / 256, 256, 0, bl::g_stream>>>(
        g_wo_tmp, M, bl::as_t<float>(conv_state_f32), bl::g_prefill_cursor);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_router(uint64_t x_bf16, int32_t M,
                  uint64_t w_bf16, uint64_t bias_f32,
                  uint64_t out_idx_i32, uint64_t out_wts_f32) {
    if (M <= 0) return -1;
    if (!ensure_dense_scratch(M)) return -3;
    if (M <= 8) {
        router_dot_kernel<<<dim3(bl::EXPERTS / 8, M), 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_t<const __nv_bfloat16>(w_bf16),
            bl::as_t<const float>(bias_f32),
            g_rtr_sig, g_rtr_sc);
    } else {
        router_dot_prefill_mma_kernel<<<dim3(bl::EXPERTS / 16, (M + 31) / 32), 128, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_t<const __nv_bfloat16>(w_bf16),
            bl::as_t<const float>(bias_f32),
            g_rtr_sig, g_rtr_sc);
    }
    router_topk_kernel<<<M, bl::EXPERTS, 0, bl::g_stream>>>(
        g_rtr_sig, g_rtr_sc, M,
        bl::as_t<int32_t>(out_idx_i32),
        bl::as_t<float>(out_wts_f32));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_head(uint64_t x_bf16, int32_t M,
                uint64_t w_data, uint64_t w_scale_f32, int32_t vocab,
                uint64_t out_logits_f32) {
    if (M <= 0 || M > 8 || vocab <= 0) return -1;
    int blocks = (vocab + 15) / 16;
    if (w_scale_f32 != 0) {
        head_mma_kernel<true, true><<<blocks, 6 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), vocab,
            bl::as_t<float>(out_logits_f32));
    } else {
        head_mma_kernel<false, true><<<blocks, 6 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), nullptr, vocab,
            bl::as_t<float>(out_logits_f32));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_head_raw(uint64_t x_bf16, int32_t M,
                    uint64_t w_data, uint64_t w_scale_f32, int32_t vocab,
                    uint64_t out_logits_f32) {
    if (M <= 0 || M > 8 || vocab <= 0) return -1;
    int blocks = (vocab + 15) / 16;
    if (w_scale_f32 != 0) {
        head_mma_kernel<true, false><<<blocks, 6 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), vocab,
            bl::as_t<float>(out_logits_f32));
    } else {
        head_mma_kernel<false, false><<<blocks, 6 * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), nullptr, vocab,
            bl::as_t<float>(out_logits_f32));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_argmax(uint64_t logits_f32, int32_t M, int32_t vocab, uint64_t out_tokens_i64) {
    if (M <= 0 || vocab <= 0) return -1;
    argmax_kernel<<<M, 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(logits_f32), M, vocab, bl::as_t<int64_t>(out_tokens_i64));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_spec_sample_block(uint64_t logits_f32, int32_t M, int32_t vocab,
                             uint64_t drafts_i64,
                             float temperature, float top_p,
                             uint64_t rng_seed,
                             uint64_t out_accepted_i32,
                             uint64_t out_bonus_i64) {
    return bl_sample_round(logits_f32, M, vocab, drafts_i64, temperature, top_p, rng_seed,
                           out_accepted_i32, out_bonus_i64, 0);
}

int32_t bl_sample_round(uint64_t logits_f32, int32_t M, int32_t vocab, uint64_t drafts_i64,
                        float temperature, float top_p, uint64_t rng_seed, uint64_t out_accepted_i32,
                        uint64_t out_bonus_i64, uint64_t width_i64) {
    if (M <= 0 || M > 8 || vocab <= 0) return -1;
    spec_sample_block_kernel<<<M, 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(logits_f32), M, vocab,
        bl::as_t<const int64_t>(drafts_i64),
        temperature, top_p, rng_seed, bl::as_t<const int64_t>(width_i64));
    if (cudaGetLastError() != cudaSuccess) return -2;
    finish_sample_kernel<<<1, 1, 0, bl::g_stream>>>(M,
        bl::as_t<int32_t>(out_accepted_i32),
        bl::as_t<int64_t>(out_bonus_i64));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"

const float *bl::prefill_wo() { return g_wo_tmp; }
