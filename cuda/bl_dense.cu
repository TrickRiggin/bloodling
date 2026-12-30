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

// ---- 2. Attention-Residual Block Mix + Optional RMSNorm + Tap ----
// Handles nblocks in 0..5, Q in 1..4, M >= 1.
// One CTA per token m.
__global__ void mix_kernel(const uint64_t *blocks_arr, int32_t nblocks,
                           const float *base, const float *write,
                           float *partial_out,
                           const float *queries, int32_t Q,
                           const float *norm_w,
                           __nv_bfloat16 *out_bf16, float *out_f32,
                           __nv_bfloat16 *tap_bf16, int64_t tap_stride,
                           int32_t M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int64_t row_off = (int64_t)m * bl::H;

    // 9 floats per thread covers H=2304 across 256 threads (2304 / 256 = 9 exact!)
    constexpr int ELEMS = bl::H / 256; // 9
    float new_v[ELEMS];
    float new_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < ELEMS; ++k) {
        int c = threadIdx.x + k * 256;
        float v = 0.0f;
        if (base) v += base[row_off + c];
        if (write) v += write[row_off + c];
        new_v[k] = v;
        new_sq += v * v;
        if (partial_out) partial_out[row_off + c] = v;
        if (tap_bf16 && tap_stride > 0) tap_bf16[(int64_t)m * tap_stride + c] = bl::to_bf16(v);
    }

    // Fast path: layer 0 (nblocks == 0 && Q == 1 && queries == nullptr) skips softmax mix
    if (nblocks == 0 && queries == nullptr) {
        if (out_f32) {
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) {
                int c = threadIdx.x + k * 256;
                out_f32[row_off + c] = new_v[k];
            }
        }
        if (out_bf16) {
            float total_sq = bl::block_sum<256>(new_sq);
            float inv_rms = rsqrtf(total_sq * (1.0f / (float)bl::H) + bl::EPS);
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) {
                int c = threadIdx.x + k * 256;
                out_bf16[row_off + c] = bl::to_bf16(new_v[k] * inv_rms * norm_w[c]);
            }
        }
        return;
    }

    // Stack S = [blocks[0..nblocks-1], new], total S_len = nblocks + 1 (<= 6)
    int S_len = nblocks + 1;
    float inv_rms_s[6];
    float dots[4][6]; // Q <= 4, S_len <= 6

    for (int i = 0; i < S_len; ++i) {
        float sq = 0.0f;
        if (i < nblocks) {
            const float *bp = reinterpret_cast<const float *>(static_cast<uintptr_t>(blocks_arr[i])) + row_off;
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) {
                float v = bp[threadIdx.x + k * 256];
                sq += v * v;
            }
        } else {
            sq = new_sq;
        }
        float total_sq = bl::block_sum<256>(sq);
        float ir = rsqrtf(total_sq * (1.0f / (float)bl::H) + bl::EPS);
        inv_rms_s[i] = ir;

        for (int q = 0; q < Q; ++q) {
            const float *qp = queries + (int64_t)q * bl::H;
            float d = 0.0f;
            if (i < nblocks) {
                const float *bp = reinterpret_cast<const float *>(static_cast<uintptr_t>(blocks_arr[i])) + row_off;
                #pragma unroll
                for (int k = 0; k < ELEMS; ++k) {
                    int c = threadIdx.x + k * 256;
                    d += qp[c] * (bp[c] * ir);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS; ++k) {
                    int c = threadIdx.x + k * 256;
                    d += qp[c] * (new_v[k] * ir);
                }
            }
            dots[q][i] = bl::block_sum<256>(d) * bl::INV_SQRT_H;
        }
    }

    // For each query q: softmax weights a_i, mix_q = sum_i a_i * n_i (normalized values)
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

        float mix_v[ELEMS];
        #pragma unroll
        for (int k = 0; k < ELEMS; ++k) mix_v[k] = 0.0f;

        for (int i = 0; i < S_len; ++i) {
            float scale = w[i] * inv_rms_s[i];
            if (i < nblocks) {
                const float *bp = reinterpret_cast<const float *>(static_cast<uintptr_t>(blocks_arr[i])) + row_off;
                #pragma unroll
                for (int k = 0; k < ELEMS; ++k) {
                    mix_v[k] += scale * bp[threadIdx.x + k * 256];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS; ++k) {
                    mix_v[k] += scale * new_v[k];
                }
            }
        }

        int64_t qm_off = ((int64_t)q * M + m) * bl::H;
        if (out_f32) {
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) {
                out_f32[qm_off + threadIdx.x + k * 256] = mix_v[k];
            }
        }
        if (out_bf16) {
            float msq = 0.0f;
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) msq += mix_v[k] * mix_v[k];
            float inv_rms = rsqrtf(bl::block_sum<256>(msq) * (1.0f / (float)bl::H) + bl::EPS);
            const float *nw = norm_w + (int64_t)q * bl::H;
            #pragma unroll
            for (int k = 0; k < ELEMS; ++k) {
                int c = threadIdx.x + k * 256;
                __nv_bfloat16 ob = bl::to_bf16(mix_v[k] * inv_rms * nw[c]);
                out_bf16[qm_off + c] = ob;
                if (tap_bf16 && tap_stride < 0 && q == 0) {
                    tap_bf16[(int64_t)m * (-tap_stride) + c] = ob;
                }
            }
        }
    }
}

// ---- 3. Cross-Pass Message Gates (loop passes 2 & 3) — multi-CTA 170-SM parallel ----
// Scratch buffers allocated lazily once (zero allocations inside CUDA graph capture!)
static float *g_mg_cat = nullptr;    // [3, 8, 4608] f32 (~442 KB)
static float *g_mg_gvec = nullptr;   // [3, 8, 64] f32
static float *g_mg_gated = nullptr;  // [3, 8, 2304] f32
static float *g_rtr_sig = nullptr;   // [8, 128] f32
static float *g_rtr_sc = nullptr;    // [8, 128] f32

static bool ensure_dense_scratch() {
    if (!g_mg_cat) {
        if (cudaMalloc(&g_mg_cat, (size_t)3 * 8 * (2 * bl::H) * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_mg_gvec, (size_t)3 * 8 * bl::GATE_RANK * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_mg_gated, (size_t)3 * 8 * bl::H * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_rtr_sig, (size_t)8 * bl::EXPERTS * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_rtr_sc, (size_t)8 * bl::EXPERTS * sizeof(float)) != cudaSuccess) return false;
    }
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

// K2: g_vec[g, m, r] = bf16(w_down[g, r] @ cat[g, m]) — Grid (16, G, M) = up to 48 CTAs!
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
    // 4608 / 8 = 576 uint4 chunks
    for (int blk = lane; blk < (2 * bl::H) / 8; blk += 32) {
        uint4 wp = __ldg(wr4 + blk);
        const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
        int c0 = blk * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), cp[c0 + j], acc);
    }
    acc = bl::warp_sum(acc);
    if (lane == 0) gvec_out[((int64_t)g * M + m) * bl::GATE_RANK + r] = bl::bf16_round(acc);
}

// K3: gated[g, m, c] = (1 - tanh(w_forget @ g)) * h + tanh(w_gain @ g) * msg — Grid (288, G, M) = up to 864 CTAs!
__global__ void mg_apply_kernel(const float *__restrict__ h_all, int32_t h_shared,
                                const float *__restrict__ msg_all,
                                const float *__restrict__ gvec_all, int32_t G, int32_t M,
                                const float *__restrict__ w_forget, const float *__restrict__ w_gain,
                                float *__restrict__ gated_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 8 + wid;
    int g = blockIdx.y;
    int m = blockIdx.z;
    if (c >= bl::H) return;

    const float *gv = gvec_all + ((int64_t)g * M + m) * bl::GATE_RANK;
    const float2 *wfr2 = reinterpret_cast<const float2 *>(w_forget + ((int64_t)g * bl::H + c) * bl::GATE_RANK);
    const float2 *wgr2 = reinterpret_cast<const float2 *>(w_gain   + ((int64_t)g * bl::H + c) * bl::GATE_RANK);
    float2 f2 = __ldg(wfr2 + lane);
    float2 g2 = __ldg(wgr2 + lane);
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

// ---- 4. Multi-Segment Projection GEMV (BF16 or FP8 row-scaled) ----
// Each warp computes 1 output row across all M tokens (1 <= M <= 8) simultaneously,
// reading each weight element ONCE and reusing it across all M tokens!
template <bool IS_FP8, int ROWS_PER_CTA>
__global__ void proj_gemv_kernel(const __nv_bfloat16 *xin, int32_t M,
                                 const void *w_data, const float *w_scale, int32_t R,
                                 const int32_t *seg_info, int32_t num_segs,
                                 float *out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_CTA + wid;
    if (row >= R) return;

    // Look up input_index for this row
    int in_idx = 0;
    for (int s = 0; s < num_segs; ++s) {
        int b = seg_info[s * 3 + 0];
        int e = seg_info[s * 3 + 1];
        if (row >= b && row < e) {
            in_idx = seg_info[s * 3 + 2];
            break;
        }
    }

    const __nv_bfloat16 *x_base = xin + (int64_t)in_idx * M * bl::H;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if constexpr (IS_FP8) {
        const uint8_t *wr = static_cast<const uint8_t *>(w_data) + (int64_t)row * bl::H;
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int blk = lane; blk < bl::H / 16; blk += 32) {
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
                const uint4 *xr = reinterpret_cast<const uint4 *>(x_base + (int64_t)m * bl::H + c0);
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
            if (lane == 0) out[(int64_t)m * R + row] = bl::bf16_round(v);
        }
    } else {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const __nv_bfloat16 *>(w_data) + (int64_t)row * bl::H);
        for (int blk = lane; blk < bl::H / 8; blk += 32) {
            uint4 wp = bl::ldcs_u4(wr4 + blk);
            const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
            int c0 = blk * 8;
            for (int m = 0; m < M; ++m) {
                uint4 xp = __ldg(reinterpret_cast<const uint4 *>(x_base + (int64_t)m * bl::H + c0));
                const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], __bfloat162float(xb[j]), s);
                acc[m] += s;
            }
        }
        for (int m = 0; m < M; ++m) {
            float v = bl::warp_sum(acc[m]);
            if (lane == 0) out[(int64_t)m * R + row] = bl::bf16_round(v);
        }
    }
}

// ---- 5. Attention Output Projection (wo: [2304, 3072]) + 4-Tap Depthwise sconv ----
template <bool IS_FP8, int ROWS_PER_CTA>
__global__ void proj_conv_kernel(const __nv_bfloat16 *x, int32_t M,
                                 const void *w_data, const float *w_scale,
                                 const float *conv_w, float *conv_state,
                                 int32_t record_hist,
                                 float *out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * ROWS_PER_CTA + wid;
    if (c >= bl::H) return;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if constexpr (IS_FP8) {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const uint8_t *>(w_data) + (int64_t)c * bl::Q_DIM);
        for (int blk = lane; blk < bl::Q_DIM / 16; blk += 32) {
            uint4 packed = bl::ldcs_u4(wr4 + blk);
            uint32_t ws[4] = {packed.x, packed.y, packed.z, packed.w};
            float2 wf[8];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wf[u * 2 + 0] = bl::fp8x2_to_f32x2(ws[u]);
                wf[u * 2 + 1] = bl::fp8x2_to_f32x2(ws[u] >> 16);
            }
            int k0 = blk * 16;
            for (int m = 0; m < M; ++m) {
                const uint4 *xr = reinterpret_cast<const uint4 *>(x + (int64_t)m * bl::Q_DIM + k0);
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
        float scale = __ldg(w_scale + c);
        for (int m = 0; m < M; ++m) acc[m] = bl::bf16_round(bl::warp_sum(acc[m]) * scale);
    } else {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const __nv_bfloat16 *>(w_data) + (int64_t)c * bl::Q_DIM);
        for (int blk = lane; blk < bl::Q_DIM / 8; blk += 32) {
            uint4 wp = bl::ldcs_u4(wr4 + blk);
            const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
            int k0 = blk * 8;
            for (int m = 0; m < M; ++m) {
                uint4 xp = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * bl::Q_DIM + k0));
                const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], __bfloat162float(xb[j]), s);
                acc[m] += s;
            }
        }
        for (int m = 0; m < M; ++m) acc[m] = bl::bf16_round(bl::warp_sum(acc[m]));
    }

    if (lane == 0) {
        // Post-attention 4-tap depthwise causal sconv: ext = [state[0..2], y[0..M-1]]
        float ext[11];
        ext[0] = conv_state[0 * bl::H + c];
        ext[1] = conv_state[1 * bl::H + c];
        ext[2] = conv_state[2 * bl::H + c];
        for (int m = 0; m < M; ++m) ext[3 + m] = acc[m];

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

// ---- 6. MoE Router (128 experts -> top-8 by sigmoid(logits) + bias) — 16-CTA parallel ----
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

// ---- 7. LM Head + Optional Softcap(30.0) ----
template <bool IS_FP8, bool APPLY_SOFTCAP, int ROWS_PER_CTA>
__global__ void head_kernel(const __nv_bfloat16 *x, int32_t M,
                            const void *w_data, const float *w_scale, int32_t vocab,
                            float *out_logits) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * ROWS_PER_CTA + wid;
    if (v >= vocab) return;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if constexpr (IS_FP8) {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const uint8_t *>(w_data) + (int64_t)v * bl::H);
        for (int blk = lane; blk < bl::H / 16; blk += 32) {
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
                const uint4 *xr = reinterpret_cast<const uint4 *>(x + (int64_t)m * bl::H + c0);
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
        float scale = __ldg(w_scale + v);
        for (int m = 0; m < M; ++m) {
            float dot = bl::bf16_round(bl::warp_sum(acc[m]) * scale);
            if (lane == 0) out_logits[(int64_t)m * vocab + v] = APPLY_SOFTCAP ? bl::softcapf(dot, bl::LOGIT_SOFTCAP) : dot;
        }
    } else {
        const uint4 *wr4 = reinterpret_cast<const uint4 *>(
            static_cast<const __nv_bfloat16 *>(w_data) + (int64_t)v * bl::H);
        for (int blk = lane; blk < bl::H / 8; blk += 32) {
            uint4 wp = bl::ldcs_u4(wr4 + blk);
            const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
            int c0 = blk * 8;
            for (int m = 0; m < M; ++m) {
                uint4 xp = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * bl::H + c0));
                const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], __bfloat162float(xb[j]), s);
                acc[m] += s;
            }
        }
        for (int m = 0; m < M; ++m) {
            float dot = bl::bf16_round(bl::warp_sum(acc[m]));
            if (lane == 0) out_logits[(int64_t)m * vocab + v] = APPLY_SOFTCAP ? bl::softcapf(dot, bl::LOGIT_SOFTCAP) : dot;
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
    mix_kernel<<<M, 256, 0, bl::g_stream>>>(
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
    if (G <= 0 || G > 3 || M <= 0 || M > 8) return -1;
    if (!ensure_dense_scratch()) return -3;
    mg_norm_cat_kernel<<<dim3(G, M), 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(h_f32), h_shared, bl::as_t<const float>(msg_f32), G, M, g_mg_cat);
    mg_down_kernel<<<dim3(bl::GATE_RANK / 4, G, M), 128, 0, bl::g_stream>>>(
        g_mg_cat, G, M, bl::as_t<const __nv_bfloat16>(w_down_bf16), g_mg_gvec);
    mg_apply_kernel<<<dim3(bl::H / 8, G, M), 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(h_f32), h_shared, bl::as_t<const float>(msg_f32),
        g_mg_gvec, G, M,
        bl::as_t<const float>(w_forget_f32), bl::as_t<const float>(w_gain_f32), g_mg_gated);
    mg_final_norm_kernel<<<dim3(G, M), 256, 0, bl::g_stream>>>(
        g_mg_gated, G, M, bl::as_t<const float>(norm_w_f32),
        bl::as_t<__nv_bfloat16>(out_bf16), bl::as_t<float>(out_f32));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_proj(uint64_t xin_bf16, int32_t M,
                uint64_t w_data, uint64_t w_scale_f32, int32_t R,
                uint64_t seg_info_i32, int32_t num_segs,
                uint64_t out_f32) {
    if (M <= 0 || M > 8 || R <= 0) return -1;
    constexpr int WARPS = 8;
    int blocks = (R + WARPS - 1) / WARPS;
    if (w_scale_f32 != 0) {
        proj_gemv_kernel<true, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(xin_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), R,
            bl::as_t<const int32_t>(seg_info_i32), num_segs,
            bl::as_t<float>(out_f32));
    } else {
        proj_gemv_kernel<false, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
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
    if (M <= 0 || M > 8) return -1;
    constexpr int WARPS = 8;
    int blocks = (bl::H + WARPS - 1) / WARPS;
    if (w_scale_f32 != 0) {
        proj_conv_kernel<true, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32),
            bl::as_t<const float>(conv_w_f32), bl::as_t<float>(conv_state_f32),
            bl::g_spec_record,
            bl::as_t<float>(out_f32));
    } else {
        proj_conv_kernel<false, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), nullptr,
            bl::as_t<const float>(conv_w_f32), bl::as_t<float>(conv_state_f32),
            bl::g_spec_record,
            bl::as_t<float>(out_f32));
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_router(uint64_t x_bf16, int32_t M,
                  uint64_t w_bf16, uint64_t bias_f32,
                  uint64_t out_idx_i32, uint64_t out_wts_f32) {
    if (M <= 0 || M > 8) return -1;
    if (!ensure_dense_scratch()) return -3;
    router_dot_kernel<<<dim3(bl::EXPERTS / 8, M), 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(x_bf16), M,
        bl::as_t<const __nv_bfloat16>(w_bf16),
        bl::as_t<const float>(bias_f32),
        g_rtr_sig, g_rtr_sc);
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
    constexpr int WARPS = 8;
    int blocks = (vocab + WARPS - 1) / WARPS;
    if (w_scale_f32 != 0) {
        head_kernel<true, true, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), vocab,
            bl::as_t<float>(out_logits_f32));
    } else {
        head_kernel<false, true, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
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
    constexpr int WARPS = 8;
    int blocks = (vocab + WARPS - 1) / WARPS;
    if (w_scale_f32 != 0) {
        head_kernel<true, false, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(x_bf16), M,
            bl::as_ptr(w_data), bl::as_t<const float>(w_scale_f32), vocab,
            bl::as_t<float>(out_logits_f32));
    } else {
        head_kernel<false, false, WARPS><<<blocks, WARPS * 32, 0, bl::g_stream>>>(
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

} // extern "C"
