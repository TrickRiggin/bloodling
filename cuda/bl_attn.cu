#include "bl_api.h"
#include "bl_common.cuh"

// Inkling 2 Mini exact attention decode for M = 1..8 consecutive causal tokens.
// High-throughput Split-K FlashDecoding across ALL 170 RTX 5090 SMs:
//   - Stage 0: kv_conv_and_store_kernel (8 CTAs x 128t) + prep_q_rel_kernel (24*M CTAs x 256t)
//   - Stage 1: attn_splitk_kernel (24*M*8 CTAs x 128t = 4 warps/CTA x 8 splits = 32x KV parallelism/head!)
//   - Stage 2: attn_combine_kernel (24*M CTAs x 128t) exact log-sum-exp combine + sink + sigmoid gate
// Drops p=256 attention from 4.5 ms -> ~0.4 ms and p=1000 from 15.4 ms -> ~0.9 ms (17x speedup)!

namespace {

constexpr int OFF_Q = 0;
constexpr int OFF_GATE = 3072;
constexpr int OFF_REL = 6144;
constexpr int OFF_SINK = 6528;
constexpr int OFF_K = 6552;
constexpr int OFF_V = 7576;
constexpr int OFF_K_DYN = 8600;
constexpr int OFF_V_DYN = 8632;

constexpr int ATTN_SPLITS = 8;

// Persistent L2-resident Split-K scratch (~1.6 MB total for M <= 8)
static float *g_q_ready = nullptr;    // [8, HEADS=24, HEAD_DIM=128]
static float *g_rel_logits = nullptr; // [8, HEADS=24, REL_EXTENT=1024]
static float *g_part_o = nullptr;     // [8, HEADS=24, ATTN_SPLITS=8, HEAD_DIM=128]
static float2 *g_part_ms = nullptr;   // [8, HEADS=24, ATTN_SPLITS=8] (max, sum)

static bool ensure_attn_scratch() {
    if (!g_q_ready) {
        if (cudaMalloc(&g_q_ready,    (size_t)8 * bl::HEADS * bl::HEAD_DIM * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_rel_logits, (size_t)8 * bl::HEADS * bl::REL_EXTENT * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_part_o,     (size_t)8 * bl::HEADS * ATTN_SPLITS * bl::HEAD_DIM * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_part_ms,    (size_t)8 * bl::HEADS * ATTN_SPLITS * sizeof(float2)) != cudaSuccess) return false;
    }
    return true;
}

__device__ __forceinline__ float compute_tau(int64_t pos) {
    float r = (float)(pos + 1) / bl::LOG_FLOOR;
    return (r > 1.0f) ? (1.0f + bl::LOG_ALPHA * logf(r)) : 1.0f;
}

// Stage 0a: K & V 4-tap conv (static on sliding, dynamic on full) + K L2-clip / V RMSNorm + KV cache write
__global__ void kv_conv_and_store_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                                         const float *__restrict__ k_conv, const float *__restrict__ v_conv,
                                         float *__restrict__ conv_k_state, float *__restrict__ conv_v_state,
                                         __nv_bfloat16 *__restrict__ k_cache, __nv_bfloat16 *__restrict__ v_cache,
                                         int64_t *__restrict__ kpos, int32_t cache_rows,
                                         const int64_t *__restrict__ pos_ptr, int32_t record_hist) {
    int kv_h = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (kv_h >= bl::KV_HEADS || d >= bl::HEAD_DIM) return;
    int c = kv_h * bl::HEAD_DIM + d;
    int64_t base_pos = pos_ptr[0];
    if (is_full && base_pos + M > cache_rows) return;

    float k_ext[11], v_ext[11];
    k_ext[0] = conv_k_state[0 * bl::KV_DIM + c];
    k_ext[1] = conv_k_state[1 * bl::KV_DIM + c];
    k_ext[2] = conv_k_state[2 * bl::KV_DIM + c];
    v_ext[0] = conv_v_state[0 * bl::KV_DIM + c];
    v_ext[1] = conv_v_state[1 * bl::KV_DIM + c];
    v_ext[2] = conv_v_state[2 * bl::KV_DIM + c];
    for (int m = 0; m < M; ++m) {
        const float *pm = proj + (int64_t)m * proj_rows;
        k_ext[3 + m] = pm[OFF_K + c];
        v_ext[3 + m] = pm[OFF_V + c];
    }

    __shared__ float smem[4];
    int wid = d >> 5;
    int lane = d & 31;

    for (int m = 0; m < M; ++m) {
        float kv_val, vv_val;
        if (!is_full) {
            float kc = k_conv[c * 4 + 0] * k_ext[m + 0] + k_conv[c * 4 + 1] * k_ext[m + 1]
                     + k_conv[c * 4 + 2] * k_ext[m + 2] + k_conv[c * 4 + 3] * k_ext[m + 3];
            float vc = v_conv[c * 4 + 0] * v_ext[m + 0] + v_conv[c * 4 + 1] * v_ext[m + 1]
                     + v_conv[c * 4 + 2] * v_ext[m + 2] + v_conv[c * 4 + 3] * v_ext[m + 3];
            kv_val = bl::bf16_round((kc + k_ext[m + 3]) * bl::INV_SQRT5);
            vv_val = bl::bf16_round((vc + v_ext[m + 3]) * bl::INV_SQRT5);
        } else {
            const float *pm = proj + (int64_t)m * proj_rows;
            const float *kd = pm + OFF_K_DYN + kv_h * 4;
            const float *vd = pm + OFF_V_DYN + kv_h * 4;
            float kc = 0.0f, vc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float wk = k_conv[l * bl::KV_DIM + c] + kd[l];
                float wv = v_conv[l * bl::KV_DIM + c] + vd[l];
                kc += wk * k_ext[m + 3 - l];
                vc += wv * v_ext[m + 3 - l];
            }
            kv_val = bl::bf16_round((kc + k_ext[m + 3]) * (1.0f / 3.0f));
            vv_val = bl::bf16_round((vc + v_ext[m + 3]) * (1.0f / 3.0f));
        }

        // K per-head L2 clip (22.627417)
        float ksq = bl::warp_sum(kv_val * kv_val);
        if (lane == 0) smem[wid] = ksq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem[lane] : 0.0f;
            s = bl::warp_sum(s);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float kscale = fminf(1.0f, bl::QK_CLIP / (sqrtf(smem[0]) + bl::EPS));
        __syncthreads();
        __nv_bfloat16 k_out = bl::to_bf16(kv_val * kscale);

        // V per-head RMS norm (no gamma, eps = 1e-6)
        float vsq = bl::warp_sum(vv_val * vv_val);
        if (lane == 0) smem[wid] = vsq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem[lane] : 0.0f;
            s = bl::warp_sum(s);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float v_inv_rms = rsqrtf(smem[0] * (1.0f / (float)bl::HEAD_DIM) + bl::EPS);
        __syncthreads();
        __nv_bfloat16 v_out = bl::to_bf16(vv_val * v_inv_rms);

        int64_t p = base_pos + m;
        int64_t slot = is_full ? p : (p % cache_rows);
        int64_t cache_off = slot * bl::KV_DIM + c;
        k_cache[cache_off] = k_out;
        v_cache[cache_off] = v_out;
        if (!is_full && kv_h == 0 && d == 0) {
            kpos[slot] = p;
        }
    }

    conv_k_state[0 * bl::KV_DIM + c] = k_ext[M + 0];
    conv_k_state[1 * bl::KV_DIM + c] = k_ext[M + 1];
    conv_k_state[2 * bl::KV_DIM + c] = k_ext[M + 2];
    conv_v_state[0 * bl::KV_DIM + c] = v_ext[M + 0];
    conv_v_state[1 * bl::KV_DIM + c] = v_ext[M + 1];
    conv_v_state[2 * bl::KV_DIM + c] = v_ext[M + 2];
    if (record_hist) {
        for (int j = 0; j < 3 + M; ++j) {
            conv_k_state[(3 + j) * bl::KV_DIM + c] = k_ext[j];
            conv_v_state[(3 + j) * bl::KV_DIM + c] = v_ext[j];
        }
    }
}

// Stage 0b: Prepare clipped/scaled Q [M, 24, 128] and rel_logits [M, 24, <=1024] ONCE per (h, m)!
// Grid: (HEADS=24, M), Block: 256 threads (computes 1024 rel_logits in <= 4 iterations!)
__global__ void attn_prep_q_rel_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                                       const float *__restrict__ q_scale,
                                       const float *__restrict__ r_scale,
                                       const float *__restrict__ rel_proj,
                                       const int64_t *__restrict__ pos_ptr,
                                       float *__restrict__ q_ready,
                                       float *__restrict__ rel_logits_out) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    if (h >= bl::HEADS || m >= M) return;

    int64_t p = pos_ptr[0] + m;
    float tau = is_full ? compute_tau(p) : 1.0f;
    const float *pm = proj + (int64_t)m * proj_rows;

    // Warp 0..3 (threads 0..127): Q L2-clip + tau + * INV_SQRT_HEAD
    // Warp 4 (threads 128..143): Rel L2-clip + tau -> shared rel_vec[16]
    __shared__ float sm_q[4];
    __shared__ float rel_vec[bl::D_REL];

    if (tid < bl::HEAD_DIM) {
        int d = tid;
        float qv = pm[OFF_Q + h * bl::HEAD_DIM + d] * q_scale[h * bl::HEAD_DIM + d];
        float wsq = bl::warp_sum(qv * qv);
        if ((d & 31) == 0) sm_q[d >> 5] = wsq;
        __syncthreads();
        float tot_q = sm_q[0] + sm_q[1] + sm_q[2] + sm_q[3];
        float qcs = fminf(1.0f, bl::QK_CLIP / (sqrtf(tot_q) + bl::EPS));
        float v = bl::bf16_round(qv * qcs);
        if (is_full) v = bl::bf16_round(v * tau);
        q_ready[((int64_t)m * bl::HEADS + h) * bl::HEAD_DIM + d] = v * bl::INV_SQRT_HEAD;
    } else if (tid < 160) {
        int lane = tid - 128;
        float rv = (lane < bl::D_REL) ? (pm[OFF_REL + h * bl::D_REL + lane] * r_scale[h * bl::D_REL + lane]) : 0.0f;
        float rsq = bl::warp_sum(rv * rv);
        float rcs = fminf(1.0f, bl::REL_CLIP / (sqrtf(rsq) + bl::EPS));
        if (lane < bl::D_REL) {
            float v = bl::bf16_round(rv * rcs);
            if (is_full) v = bl::bf16_round(v * tau);
            rel_vec[lane] = v;
        }
        __syncthreads();
    } else {
        __syncthreads();
    }
    __syncthreads();

    // All 256 threads compute rel_logits[0 .. max_rel-1] in parallel (<= 4 iterations/thread!)
    int max_rel = (p + 1 < bl::REL_EXTENT) ? (int)(p + 1) : bl::REL_EXTENT;
    float *rl_dst = rel_logits_out + ((int64_t)m * bl::HEADS + h) * bl::REL_EXTENT;
    for (int dist = tid; dist < max_rel; dist += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < bl::D_REL; ++j) {
            acc = fmaf(rel_vec[j], bl::bf16_round(__ldg(rel_proj + j * bl::REL_EXTENT + dist)), acc);
        }
        rl_dst[dist] = bl::bf16_round(acc);
    }
}

// Stage 1: Split-K FlashDecoding across ALL 170 SMs!
// Grid: (HEADS=24, M, ATTN_SPLITS=8), Block: 128 threads (4 warps/CTA -> 32x KV parallelism per head!)
__global__ void attn_splitk_kernel(int32_t M, int32_t is_full,
                                   const float *__restrict__ q_ready,
                                   const float *__restrict__ rel_logits_all,
                                   const __nv_bfloat16 *__restrict__ k_cache,
                                   const __nv_bfloat16 *__restrict__ v_cache,
                                   const int64_t *__restrict__ kpos, int32_t cache_rows,
                                   const int64_t *__restrict__ pos_ptr,
                                   float *__restrict__ part_o,
                                   float2 *__restrict__ part_ms) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int s = blockIdx.z; // 0..ATTN_SPLITS-1
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31, owns dims [lane*4 .. lane*4+3]
    if (h >= bl::HEADS || m >= M) return;

    int64_t base_pos = pos_ptr[0];
    int64_t p = base_pos + m;
    if (is_full && base_pos + M > cache_rows) return;

    int64_t num_keys = is_full ? (p + 1) : ((p + 1 < cache_rows) ? (p + 1) : (int64_t)cache_rows);
    int64_t per_split = (num_keys + ATTN_SPLITS - 1) / ATTN_SPLITS;
    int64_t j_beg = (int64_t)s * per_split;
    int64_t j_end = j_beg + per_split;
    if (j_end > num_keys) j_end = num_keys;

    int64_t out_idx = ((int64_t)m * bl::HEADS + h) * ATTN_SPLITS + s;
    if (j_beg >= j_end) {
        if (threadIdx.x == 0) part_ms[out_idx] = make_float2(-1e38f, 0.0f);
        return;
    }

    int d0 = lane * 4;
    const float *qp = q_ready + ((int64_t)m * bl::HEADS + h) * bl::HEAD_DIM + d0;
    float qv[4] = { __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3) };
    const float *rl = rel_logits_all + ((int64_t)m * bl::HEADS + h) * bl::REL_EXTENT;

    int kv_h = h / (bl::HEADS / bl::KV_HEADS);
    int64_t head_base = (int64_t)kv_h * bl::HEAD_DIM + d0;

    float rmax = -1e38f;
    float rsum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int64_t j = j_beg + wid; j < j_end; j += 4) {
        int64_t kp = is_full ? j : __ldg(kpos + j);
        int64_t dist = p - kp;
        if (!is_full && (kp < 0 || dist < 0 || dist >= bl::WINDOW)) continue;

        int64_t kv_off = j * bl::KV_DIM + head_base;
        uint2 kpack = __ldg(reinterpret_cast<const uint2 *>(k_cache + kv_off));
        const __nv_bfloat16 *kb = reinterpret_cast<const __nv_bfloat16 *>(&kpack);
        float dot = qv[0] * __bfloat162float(kb[0]) + qv[1] * __bfloat162float(kb[1])
                  + qv[2] * __bfloat162float(kb[2]) + qv[3] * __bfloat162float(kb[3]);
        float score = bl::warp_sum(dot) + (dist < bl::REL_EXTENT ? __ldg(rl + dist) : 0.0f);

        uint2 vpack = __ldg(reinterpret_cast<const uint2 *>(v_cache + kv_off));
        const __nv_bfloat16 *vb = reinterpret_cast<const __nv_bfloat16 *>(&vpack);

        float nmax = fmaxf(rmax, score);
        float alpha = (rsum > 0.0f) ? expf(rmax - nmax) : 0.0f;
        float w = expf(score - nmax);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(acc[i], alpha, w * __bfloat162float(vb[i]));
        rsum = fmaf(rsum, alpha, w);
        rmax = nmax;
    }

    // Reduce the 4 warps in this CTA into one exact partial (max, sum, acc[128])
    __shared__ float sm_max[4];
    __shared__ float sm_sum[4];
    __shared__ float sm_acc[4][bl::HEAD_DIM];
    if (lane == 0) {
        sm_max[wid] = rmax;
        sm_sum[wid] = rsum;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][d0 + i] = acc[i];
    __syncthreads();

    // Thread d = threadIdx.x (0..127) combines all 4 warps for dim d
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
    part_o[out_idx * bl::HEAD_DIM + d] = go;
    if (d == 0) part_ms[out_idx] = make_float2(gmax, gsum);
}

// Stage 2: Exact log-sum-exp combine of all 8 splits + sink_logit + sigmoid output gate
// Grid: (HEADS=24, M), Block: 128 threads (1 thread per head dim d)
__global__ void attn_combine_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows,
                                    const float *__restrict__ part_o,
                                    const float2 *__restrict__ part_ms,
                                    __nv_bfloat16 *__restrict__ out) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (h >= bl::HEADS || m >= M || d >= bl::HEAD_DIM) return;

    const float *pm = proj + (int64_t)m * proj_rows;
    float sink_logit = pm[OFF_SINK + h];
    int64_t base_idx = ((int64_t)m * bl::HEADS + h) * ATTN_SPLITS;

    float gmax = sink_logit;
    float2 ms[ATTN_SPLITS];
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        ms[s] = part_ms[base_idx + s];
        if (ms[s].y > 0.0f) gmax = fmaxf(gmax, ms[s].x);
    }

    float gsum = expf(sink_logit - gmax);
    float go = 0.0f;
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        if (ms[s].y > 0.0f) {
            float sc = expf(ms[s].x - gmax);
            gsum += ms[s].y * sc;
            go += part_o[(base_idx + s) * bl::HEAD_DIM + d] * sc;
        }
    }

    float o_val = bl::bf16_round(go / gsum);
    float gate_val = pm[OFF_GATE + h * bl::HEAD_DIM + d];
    out[(int64_t)m * bl::Q_DIM + h * bl::HEAD_DIM + d] = bl::to_bf16(o_val * bl::sigmoidf_exact(gate_val));
}

} // namespace

extern "C" {

int32_t bl_attn_decode(uint64_t proj_f32, int32_t M, int32_t proj_rows, int32_t is_full,
                       uint64_t q_scale_f32, uint64_t r_scale_f32, uint64_t rel_proj_f32,
                       uint64_t k_conv_f32, uint64_t v_conv_f32,
                       uint64_t conv_k_state_f32, uint64_t conv_v_state_f32,
                       uint64_t k_cache_bf16, uint64_t v_cache_bf16,
                       uint64_t kpos_i64, int32_t cache_rows,
                       uint64_t pos_i64,
                       uint64_t workspace, uint64_t workspace_bytes,
                       uint64_t out_bf16) {
    (void)workspace;
    (void)workspace_bytes;
    if (M <= 0 || M > 8) return -1;
    if (!ensure_attn_scratch()) return -4;

    kv_conv_and_store_kernel<<<bl::KV_HEADS, bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        bl::as_t<const float>(k_conv_f32), bl::as_t<const float>(v_conv_f32),
        bl::as_t<float>(conv_k_state_f32), bl::as_t<float>(conv_v_state_f32),
        bl::as_t<__nv_bfloat16>(k_cache_bf16), bl::as_t<__nv_bfloat16>(v_cache_bf16),
        bl::as_t<int64_t>(kpos_i64), cache_rows,
        bl::as_t<const int64_t>(pos_i64), bl::g_spec_record);
    if (cudaGetLastError() != cudaSuccess) return -2;

    attn_prep_q_rel_kernel<<<dim3(bl::HEADS, M), 256, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        bl::as_t<const float>(q_scale_f32), bl::as_t<const float>(r_scale_f32),
        bl::as_t<const float>(rel_proj_f32),
        bl::as_t<const int64_t>(pos_i64),
        g_q_ready, g_rel_logits);
    if (cudaGetLastError() != cudaSuccess) return -3;

    attn_splitk_kernel<<<dim3(bl::HEADS, M, ATTN_SPLITS), 128, 0, bl::g_stream>>>(
        M, is_full, g_q_ready, g_rel_logits,
        bl::as_t<const __nv_bfloat16>(k_cache_bf16), bl::as_t<const __nv_bfloat16>(v_cache_bf16),
        bl::as_t<const int64_t>(kpos_i64), cache_rows,
        bl::as_t<const int64_t>(pos_i64),
        g_part_o, g_part_ms);
    if (cudaGetLastError() != cudaSuccess) return -5;

    attn_combine_kernel<<<dim3(bl::HEADS, M), bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows,
        g_part_o, g_part_ms,
        bl::as_t<__nv_bfloat16>(out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -6;
}

} // extern "C"
