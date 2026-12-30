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

// ---- 2. Attention-Residual Block Mix + Optional RMSNorm + Tap (Vectorized float4 + Single-Barrier) ----
// 192 threads (6 warps) x 3 float4 (12 floats) = 2304 exact!
// Computes sq + all Q query dots in ONE memory pass + ONE __syncthreads() per stack entry.
__global__ void __launch_bounds__(192)
mix_kernel(const uint64_t *__restrict__ blocks_arr, int32_t nblocks,
           const float *__restrict__ base, const float *__restrict__ write,
           float *__restrict__ partial_out,
           const float *__restrict__ queries, int32_t Q,
           const float *__restrict__ norm_w,
           __nv_bfloat16 *__restrict__ out_bf16, float *__restrict__ out_f32,
           __nv_bfloat16 *__restrict__ tap_bf16, int64_t tap_stride,
           int32_t M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..5
    int lane = tid & 31;
    int64_t row_off = (int64_t)m * bl::H;
    int64_t row_off4 = row_off >> 2;

    __shared__ float s_red[2][6][5];
    int par = 0;

    float4 new_v[3];
    float new_sq = 0.0f;
    const float4 *base4 = base ? reinterpret_cast<const float4 *>(base) + row_off4 : nullptr;
    const float4 *write4 = write ? reinterpret_cast<const float4 *>(write) + row_off4 : nullptr;
    float4 *part4 = partial_out ? reinterpret_cast<float4 *>(partial_out) + row_off4 : nullptr;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = tid + k * 192;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base4) {
            float4 b = base4[c4];
            v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        }
        if (write4) {
            float4 w = write4[c4];
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        new_v[k] = v;
        new_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, new_sq))));
        if (part4) part4[c4] = v;
        if (tap_bf16 && tap_stride > 0) {
            int c = c4 * 4;
            int64_t toff = (int64_t)m * tap_stride + c;
            tap_bf16[toff + 0] = bl::to_bf16(v.x);
            tap_bf16[toff + 1] = bl::to_bf16(v.y);
            tap_bf16[toff + 2] = bl::to_bf16(v.z);
            tap_bf16[toff + 3] = bl::to_bf16(v.w);
        }
    }

    // Fast path: layer 0 (nblocks == 0 && Q == 1 && queries == nullptr) skips softmax mix
    if (nblocks == 0 && queries == nullptr) {
        if (out_f32) {
            float4 *of4 = reinterpret_cast<float4 *>(out_f32) + row_off4;
            #pragma unroll
            for (int k = 0; k < 3; ++k) of4[tid + k * 192] = new_v[k];
        }
        if (out_bf16) {
            float wsq = bl::warp_sum(new_sq);
            if (lane == 0) s_red[0][wid][0] = wsq;
            __syncthreads();
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 6; ++w) total_sq += s_red[0][w][0];
            float inv_rms = rsqrtf(total_sq * (1.0f / (float)bl::H) + bl::EPS);
            const float4 *nw4 = reinterpret_cast<const float4 *>(norm_w);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                int c4 = tid + k * 192;
                float4 nw = __ldg(nw4 + c4);
                int64_t oo = row_off + c4 * 4;
                out_bf16[oo + 0] = bl::to_bf16(new_v[k].x * inv_rms * nw.x);
                out_bf16[oo + 1] = bl::to_bf16(new_v[k].y * inv_rms * nw.y);
                out_bf16[oo + 2] = bl::to_bf16(new_v[k].z * inv_rms * nw.z);
                out_bf16[oo + 3] = bl::to_bf16(new_v[k].w * inv_rms * nw.w);
            }
        }
        return;
    }

    int S_len = nblocks + 1;
    float inv_rms_s[6];
    float dots[4][6];
    const float4 *q4_base = reinterpret_cast<const float4 *>(queries);

    for (int i = 0; i < S_len; ++i) {
        float sq = 0.0f;
        float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float4 *bp4 = (i < nblocks)
            ? (reinterpret_cast<const float4 *>(static_cast<uintptr_t>(blocks_arr[i])) + row_off4)
            : nullptr;

        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = tid + k * 192;
            float4 bv = bp4 ? bp4[c4] : new_v[k];
            if (bp4) sq = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sq))));
            for (int q = 0; q < Q; ++q) {
                float4 qv = __ldg(q4_base + (int64_t)q * (bl::H / 4) + c4);
                dq[q] = fmaf(qv.x, bv.x, fmaf(qv.y, bv.y, fmaf(qv.z, bv.z, fmaf(qv.w, bv.w, dq[q]))));
            }
        }
        if (!bp4) sq = new_sq;

        float wsq = bl::warp_sum(sq);
        float wdq[4];
        for (int q = 0; q < Q; ++q) wdq[q] = bl::warp_sum(dq[q]);
        if (lane == 0) {
            s_red[par][wid][0] = wsq;
            for (int q = 0; q < Q; ++q) s_red[par][wid][1 + q] = wdq[q];
        }
        __syncthreads();

        float tsq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 6; ++w) tsq += s_red[par][w][0];
        float ir = rsqrtf(tsq * (1.0f / (float)bl::H) + bl::EPS);
        inv_rms_s[i] = ir;
        for (int q = 0; q < Q; ++q) {
            float td = 0.0f;
            #pragma unroll
            for (int w = 0; w < 6; ++w) td += s_red[par][w][1 + q];
            dots[q][i] = td * ir * bl::INV_SQRT_H;
        }
        par ^= 1;
    }

    for (int q = 0; q < Q; ++q) {
        float mx = dots[q][0];
        for (int i = 1; i < S_len; ++i) mx = fmaxf(mx, dots[q][i]);
        float w[6];
        float sum_w = 0.0f;
        for (int i = 0; i < S_len; ++i) {
            w[i] = expf(dots[q][i] - mx);
            sum_w += w[i];
        }
        float inv_sw = 1.0f / sum_w;
        for (int i = 0; i < S_len; ++i) w[i] *= inv_sw;

        float4 mv[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) mv[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int i = 0; i < S_len; ++i) {
            float scale = w[i] * inv_rms_s[i];
            if (i < nblocks) {
                const float4 *bp4 = reinterpret_cast<const float4 *>(static_cast<uintptr_t>(blocks_arr[i])) + row_off4;
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    float4 bv = bp4[tid + k * 192];
                    mv[k].x = fmaf(scale, bv.x, mv[k].x);
                    mv[k].y = fmaf(scale, bv.y, mv[k].y);
                    mv[k].z = fmaf(scale, bv.z, mv[k].z);
                    mv[k].w = fmaf(scale, bv.w, mv[k].w);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    mv[k].x = fmaf(scale, new_v[k].x, mv[k].x);
                    mv[k].y = fmaf(scale, new_v[k].y, mv[k].y);
                    mv[k].z = fmaf(scale, new_v[k].z, mv[k].z);
                    mv[k].w = fmaf(scale, new_v[k].w, mv[k].w);
                }
            }
        }

        int64_t qm_off = ((int64_t)q * M + m) * bl::H;
        if (out_f32) {
            float4 *of4 = reinterpret_cast<float4 *>(out_f32) + (qm_off >> 2);
            #pragma unroll
            for (int k = 0; k < 3; ++k) of4[tid + k * 192] = mv[k];
        }
        if (out_bf16) {
            float msq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                msq = fmaf(mv[k].x, mv[k].x, fmaf(mv[k].y, mv[k].y, fmaf(mv[k].z, mv[k].z, fmaf(mv[k].w, mv[k].w, msq))));
            }
            float wmsq = bl::warp_sum(msq);
            if (lane == 0) s_red[par][wid][0] = wmsq;
            __syncthreads();
            float tmsq = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 6; ++wi) tmsq += s_red[par][wi][0];
            par ^= 1;
            float inv_rms = rsqrtf(tmsq * (1.0f / (float)bl::H) + bl::EPS);
            const float4 *nw4 = reinterpret_cast<const float4 *>(norm_w + (int64_t)q * bl::H);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                int c4 = tid + k * 192;
                float4 nw = __ldg(nw4 + c4);
                int c = c4 * 4;
                __nv_bfloat16 b0 = bl::to_bf16(mv[k].x * inv_rms * nw.x);
                __nv_bfloat16 b1 = bl::to_bf16(mv[k].y * inv_rms * nw.y);
                __nv_bfloat16 b2 = bl::to_bf16(mv[k].z * inv_rms * nw.z);
                __nv_bfloat16 b3 = bl::to_bf16(mv[k].w * inv_rms * nw.w);
                out_bf16[qm_off + c + 0] = b0;
                out_bf16[qm_off + c + 1] = b1;
                out_bf16[qm_off + c + 2] = b2;
                out_bf16[qm_off + c + 3] = b3;
                if (tap_bf16 && tap_stride < 0 && q == 0) {
                    int64_t toff = (int64_t)m * (-tap_stride) + c;
                    tap_bf16[toff + 0] = b0;
                    tap_bf16[toff + 1] = b1;
                    tap_bf16[toff + 2] = b2;
                    tap_bf16[toff + 3] = b3;
                }
            }
        }
    }
}

// ---- 3. Cross-Pass Message Gates (loop passes 2 & 3) — multi-CTA 170-SM parallel ----
// Scratch buffers are allocated once at MAX_PREFILL_M=1024 (96 MB total) and never freed,
// so CUDA Graphs captured for decode & prefill always keep valid device pointers.
static int32_t g_dense_scratch_cap = 0;
static float *g_mg_cat = nullptr;    // [3, 1024, 4608] f32
static float *g_mg_gvec = nullptr;   // [3, 1024, 64] f32
static float *g_mg_gated = nullptr;  // [3, 1024, 2304] f32
static float *g_rtr_sig = nullptr;   // [1024, 128] f32
static float *g_rtr_sc = nullptr;    // [1024, 128] f32
static float *g_wo_tmp = nullptr;    // [1024, 2304] f32 (for M > 8 prefill wo + sconv)

static bool ensure_dense_scratch(int32_t need_m = 8) {
    if (need_m > bl::MAX_PREFILL_M) return false;
    if (g_dense_scratch_cap >= bl::MAX_PREFILL_M) return true;
    constexpr int32_t CAP = bl::MAX_PREFILL_M;
    if (cudaMalloc(&g_mg_cat,   (size_t)3 * CAP * (2 * bl::H) * sizeof(float)) != cudaSuccess) return false;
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
    float *dst = cat_out + ((int64_t)g * M + m) * (2 * bl::H);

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
        dst[c] = bl::bf16_round(hv[k] * ih);
        dst[bl::H + c] = bl::bf16_round(mv[k] * im);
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

__global__ void spec_sample_block_kernel(const float *__restrict__ logits, int32_t M, int32_t vocab,
                                         const int64_t *__restrict__ drafts,
                                         float temperature, float top_p, uint64_t rng_seed,
                                         int32_t *__restrict__ out_accepted,
                                         int64_t *__restrict__ out_bonus) {
    int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t s_stop;
    __shared__ float s_thr;
    __shared__ float s_sum;
    __shared__ float s_mx;
    __shared__ int32_t s_argmax;

    if (tid == 0) s_stop = 0;
    __syncthreads();

    bool greedy = (temperature <= 1e-6f);
    float inv_t = greedy ? 1.0f : (1.0f / temperature);
    float clamped_top_p = fminf(fmaxf(top_p, 1e-5f), 1.0f);

    for (int s = 0; s < M; ++s) {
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
                continue;
            }
            if (tid == 0) {
                out_accepted[0] = s;
                out_bonus[0] = (int64_t)amax;
            }
            return;
        }

        // 2. Full softmax partition Z = sum_v exp((logit_v - mx) / T)
        float lsum = 0.0f;
        for (int i = tid; i < vocab; i += 256) {
            lsum += expf((row[i] - mx) * inv_t);
        }
        sv[tid] = lsum;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sv[tid] += sv[tid + stride];
            __syncthreads();
        }
        float z_all = sv[0];

        // 3. Exact top-p threshold via 18-step parallel binary search when top_p < 0.9999
        float thr = -1e38f;
        float z_nuc = z_all;
        if (clamped_top_p < 0.9999f) {
            float lo = mx - 20.0f * temperature;
            float hi = mx;
            for (int it = 0; it < 18; ++it) {
                float mid = 0.5f * (lo + hi);
                float ms = 0.0f;
                for (int i = tid; i < vocab; i += 256) {
                    float v = row[i];
                    if (v >= mid) ms += expf((v - mx) * inv_t);
                }
                sv[tid] = ms;
                __syncthreads();
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride) sv[tid] += sv[tid + stride];
                    __syncthreads();
                }
                float mass = sv[0] / z_all;
                if (mass > clamped_top_p) lo = mid; else hi = mid;
            }
            thr = lo;
            float ns = 0.0f;
            for (int i = tid; i < vocab; i += 256) {
                float v = row[i];
                if (v >= thr) ns += expf((v - mx) * inv_t);
            }
            sv[tid] = ns;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) sv[tid] += sv[tid + stride];
                __syncthreads();
            }
            z_nuc = sv[0];
        }
        if (tid == 0) { s_thr = thr; s_sum = z_nuc; }
        __syncthreads();
        thr = s_thr;
        z_nuc = s_sum;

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
            if (s_stop == 0) continue; // Accepted draft[s]! Move to next slot.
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
            out_accepted[0] = s;
            out_bonus[0] = (si[0] >= 0) ? (int64_t)si[0] : (int64_t)amax;
        }
        return;
    }
}

// ---- 10. High-Throughput Prefill Tiled Blackwell MMA GEMMs (M > 8, up to M=1024!) ----
// 64 rows x 32 tokens x 64 K-step, 8 warps (256 threads), 4x2 warp tiling -> 48 regs, 13.8 KB smem (5 CTAs/SM)!
// Supports multi-segment `bl_proj` (with exact row-level segment lookup on straddling tiles)
// AND plain dense GEMM (`num_segs == 0`, used by `bl_proj_conv` wo)!
template <bool IS_FP8>
__global__ void __launch_bounds__(256)
dense_prefill_mma_kernel(const __nv_bfloat16 *__restrict__ xin, int32_t M, int32_t K,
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

    // Bank-conflict-free padded smem: 13.8 KB total -> 5 CTAs/SM!
    __shared__ uint32_t sW[64 * 36];
    __shared__ uint32_t sX[32 * 36];

    int row_load = tid >> 2;   // 0..63
    int w_chk4   = tid & 3;    // 0..3 (16 BF16 = 8 uint32_t per thread)
    int tok_load = tid >> 3;   // 0..31
    int x_chk8   = tid & 7;    // 0..7 (8 BF16 = 4 uint32_t per thread)
    int g_row = r0 + row_load;
    int g_tok = m0 + tok_load;
    int row_bytes = IS_FP8 ? K : (K * 2);
    const uint8_t *w_row_ptr = static_cast<const uint8_t *>(w_data) + (int64_t)(g_row < R ? g_row : 0) * row_bytes;
    int my_row_in = (num_segs > 0 && g_row < R) ? seg_lookup(seg_info, num_segs, g_row) : 0;

    int ra = r0 + wr * 16 + g;
    int rb = ra + 8;
    int ra_in = (num_segs > 0 && ra < R) ? seg_lookup(seg_info, num_segs, ra) : 0;
    int rb_in = (num_segs > 0 && rb < R) ? seg_lookup(seg_info, num_segs, rb) : 0;

    for (int cur_in = 0; cur_in < 3; ++cur_in) {
        if ((in_mask & (1 << cur_in)) == 0) continue;
        const __nv_bfloat16 *x_base = xin + (int64_t)cur_in * M * K;
        bool valid_w = (g_row < R) && (!straddles || my_row_in == cur_in);

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < K; k0 += 64) {
            uint32_t *sw_dst = sW + row_load * 36 + w_chk4 * 8;
            if (valid_w) {
                if constexpr (IS_FP8) {
                    uint4 p = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + k0 + w_chk4 * 16));
                    uint32_t w4[4] = {p.x, p.y, p.z, p.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sw_dst[2 * j + 0] = bl::e4m3x2_to_bf16x2(w4[j]);
                        sw_dst[2 * j + 1] = bl::e4m3x2_to_bf16x2(w4[j] >> 16);
                    }
                } else {
                    const uint4 *wp = reinterpret_cast<const uint4 *>(w_row_ptr + (k0 + w_chk4 * 16) * 2);
                    uint4 q0 = __ldg(wp + 0);
                    uint4 q1 = __ldg(wp + 1);
                    sw_dst[0] = q0.x; sw_dst[1] = q0.y; sw_dst[2] = q0.z; sw_dst[3] = q0.w;
                    sw_dst[4] = q1.x; sw_dst[5] = q1.y; sw_dst[6] = q1.z; sw_dst[7] = q1.w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sw_dst[j] = 0;
            }

            uint32_t *sx_dst = sX + tok_load * 36 + x_chk8 * 4;
            if (g_tok < M) {
                uint4 qx = __ldg(reinterpret_cast<const uint4 *>(x_base + (int64_t)g_tok * K + k0 + x_chk8 * 8));
                sx_dst[0] = qx.x; sx_dst[1] = qx.y; sx_dst[2] = qx.z; sx_dst[3] = qx.w;
            } else {
                sx_dst[0] = 0; sx_dst[1] = 0; sx_dst[2] = 0; sx_dst[3] = 0;
            }
            __syncthreads();

            const uint32_t *wa_sm = sW + (wr * 16 + g) * 36;
            const uint32_t *wb_sm = sW + (wr * 16 + 8 + g) * 36;
            const uint32_t *x0_sm = sX + (wt * 16 + g) * 36;
            const uint32_t *x1_sm = sX + (wt * 16 + 8 + g) * 36;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                uint32_t a0 = wa_sm[kk + t];
                uint32_t a1 = wb_sm[kk + t];
                uint32_t a2 = wa_sm[kk + 4 + t];
                uint32_t a3 = wb_sm[kk + 4 + t];
                bl::mma_bf16_m16n8k16(d0, a0, a1, a2, a3, x0_sm[kk + t], x0_sm[kk + 4 + t]);
                bl::mma_bf16_m16n8k16(d1, a0, a1, a2, a3, x1_sm[kk + t], x1_sm[kk + 4 + t]);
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

// Prefill Blackwell MMA GEMM for mg_down: [G, M, 4608] f32(bf16) @ [G, 64, 4608] bf16 -> [G, M, 64] f32(bf16)
// Grid: (4, G, (M+31)/32), Block: 128 threads (4 warps x 8 tokens = 32x weight reuse vs 1x scalar!)
__global__ void __launch_bounds__(128)
mg_down_prefill_mma_kernel(const float *__restrict__ cat_all, int32_t G, int32_t M,
                           const __nv_bfloat16 *__restrict__ w_down,
                           float *__restrict__ gvec_out) {
    int r0 = blockIdx.x * 16; // 0, 16, 32, 48
    int g_idx = blockIdx.y;   // 0..G-1
    int m0 = blockIdx.z * 32;
    if (r0 >= bl::GATE_RANK || g_idx >= G || m0 >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5; // 0..3 (tok warp: 8 tokens)
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    __shared__ uint32_t sW[16 * 36];
    __shared__ uint32_t sX[32 * 36];

    const __nv_bfloat16 *w_base = w_down + (int64_t)g_idx * bl::GATE_RANK * (2 * bl::H);
    const float *c_base = cat_all + (int64_t)g_idx * M * (2 * bl::H);

    int wr_ld = tid >> 3; // 0..15
    int wc_ld = tid & 7;  // 0..7 (8 BF16 = 4 uint32_t)
    int xr_ld = tid >> 2; // 0..31
    int xc_ld = tid & 3;  // 0..3 (16 floats -> 8 uint32_t BF16x2)

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int K = 2 * bl::H; // 4608 (exact multiple of 64)
    for (int k0 = 0; k0 < K; k0 += 64) {
        uint32_t *sw_dst = sW + wr_ld * 36 + wc_ld * 4;
        uint4 qw = __ldg(reinterpret_cast<const uint4 *>(w_base + (int64_t)(r0 + wr_ld) * K + k0 + wc_ld * 8));
        sw_dst[0] = qw.x; sw_dst[1] = qw.y; sw_dst[2] = qw.z; sw_dst[3] = qw.w;

        uint32_t *sx_dst = sX + xr_ld * 36 + xc_ld * 8;
        int gm = m0 + xr_ld;
        if (gm < M) {
            const float4 *cp = reinterpret_cast<const float4 *>(c_base + (int64_t)gm * K + k0 + xc_ld * 16);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float4 fv = __ldg(cp + v);
                __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                uint32_t u0, u1;
                memcpy(&u0, &b0, 4); memcpy(&u1, &b1, 4);
                sx_dst[2 * v + 0] = u0;
                sx_dst[2 * v + 1] = u1;
            }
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
                                          float *__restrict__ conv_state) {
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
    mix_kernel<<<M, 192, 0, bl::g_stream>>>(
        bl::as_t<const uint64_t>(blocks_dptr_arr), nblocks,
        bl::as_t<const float>(base_f32), bl::as_t<const float>(write_f32),
        bl::as_t<float>(partial_out_f32),
        bl::as_t<const float>(queries_f32), Q,
        bl::as_t<const float>(norm_w_f32),
        bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32),
        bl::as_t<__nv_bfloat16>(tap_bf16), tap_stride,
        M);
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
        dense_prefill_mma_kernel<true><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(xin_bf16), M, bl::H,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), R,
            bl::as_t<const int32_t>(seg_info_i32), num_segs,
            bl::as_t<float>(out_f32));
    } else {
        dense_prefill_mma_kernel<false><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(xin_bf16), M, bl::H,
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
        dense_prefill_mma_kernel<true><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, bl::Q_DIM,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), bl::H,
            nullptr, 0, g_wo_tmp);
    } else {
        dense_prefill_mma_kernel<false><<<grid, 256, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M, bl::Q_DIM,
            bl::as_ptr(w_data), nullptr, bl::H,
            nullptr, 0, g_wo_tmp);
    }
    sconv_parallel_kernel<<<dim3(bl::H / 256, M), 256, 0, bl::g_stream>>>(
        g_wo_tmp, M, bl::as_t<const float>(conv_w_f32),
        bl::as_t<const float>(conv_state_f32), bl::as_t<float>(out_f32));
    sconv_state_update_kernel<<<bl::H / 256, 256, 0, bl::g_stream>>>(
        g_wo_tmp, M, bl::as_t<float>(conv_state_f32));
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
    if (M <= 0 || M > 8 || vocab <= 0) return -1;
    spec_sample_block_kernel<<<1, 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(logits_f32), M, vocab,
        bl::as_t<const int64_t>(drafts_i64),
        temperature, top_p, rng_seed,
        bl::as_t<int32_t>(out_accepted_i32),
        bl::as_t<int64_t>(out_bonus_i64));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
