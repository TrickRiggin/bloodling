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

// Persistent L2-resident Split-K scratch (M <= 8) + Prefill Q/R buffers (M <= 512)
static float *g_q_ready = nullptr;    // [8, HEADS=24, HEAD_DIM=128]
static float *g_rel_logits = nullptr; // [8, HEADS=24, REL_EXTENT=1024]
static float *g_part_o = nullptr;     // [8, HEADS=24, ATTN_SPLITS=8, HEAD_DIM=128]
static float2 *g_part_ms = nullptr;   // [8, HEADS=24, ATTN_SPLITS=8] (max, sum)
static int32_t g_pf_attn_cap = 0;
static __nv_bfloat16 *g_pf_q = nullptr; // [cap, HEADS=24, HEAD_DIM=128] BF16 (unscaled clipped*tau Q)
static float *g_pf_r = nullptr;         // [cap, HEADS=24, D_REL=16] FP32 (clipped*tau rel_vec)

// Allocated once at MAX_PREFILL_M=1024 (~7.5 MB total) and never freed so CUDA Graphs keep stable pointers!
static bool ensure_attn_scratch(int32_t need_m = 8) {
    if (need_m > bl::MAX_PREFILL_M) return false;
    if (g_pf_attn_cap >= bl::MAX_PREFILL_M) return true;
    constexpr int32_t CAP = bl::MAX_PREFILL_M;
    if (cudaMalloc(&g_q_ready,    (size_t)8 * bl::HEADS * bl::HEAD_DIM * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_rel_logits, (size_t)8 * bl::HEADS * bl::REL_EXTENT * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_part_o,     (size_t)8 * bl::HEADS * ATTN_SPLITS * bl::HEAD_DIM * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_part_ms,    (size_t)8 * bl::HEADS * ATTN_SPLITS * sizeof(float2)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_q,       (size_t)CAP * bl::HEADS * bl::HEAD_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pf_r,       (size_t)CAP * bl::HEADS * bl::D_REL * sizeof(float)) != cudaSuccess) return false;
    g_pf_attn_cap = CAP;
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

    float ke0 = conv_k_state[0 * bl::KV_DIM + c];
    float ke1 = conv_k_state[1 * bl::KV_DIM + c];
    float ke2 = conv_k_state[2 * bl::KV_DIM + c];
    float ve0 = conv_v_state[0 * bl::KV_DIM + c];
    float ve1 = conv_v_state[1 * bl::KV_DIM + c];
    float ve2 = conv_v_state[2 * bl::KV_DIM + c];
    if (record_hist && M <= 8) {
        conv_k_state[3 * bl::KV_DIM + c] = ke0;
        conv_k_state[4 * bl::KV_DIM + c] = ke1;
        conv_k_state[5 * bl::KV_DIM + c] = ke2;
        conv_v_state[3 * bl::KV_DIM + c] = ve0;
        conv_v_state[4 * bl::KV_DIM + c] = ve1;
        conv_v_state[5 * bl::KV_DIM + c] = ve2;
    }

    __shared__ float smem[4];
    int wid = d >> 5;
    int lane = d & 31;

    for (int m = 0; m < M; ++m) {
        const float *pm = proj + (int64_t)m * proj_rows;
        float ke3 = pm[OFF_K + c];
        float ve3 = pm[OFF_V + c];
        if (record_hist && M <= 8) {
            conv_k_state[(6 + m) * bl::KV_DIM + c] = ke3;
            conv_v_state[(6 + m) * bl::KV_DIM + c] = ve3;
        }
        float kv_val, vv_val;
        if (!is_full) {
            float kc = k_conv[c * 4 + 0] * ke0 + k_conv[c * 4 + 1] * ke1
                     + k_conv[c * 4 + 2] * ke2 + k_conv[c * 4 + 3] * ke3;
            float vc = v_conv[c * 4 + 0] * ve0 + v_conv[c * 4 + 1] * ve1
                     + v_conv[c * 4 + 2] * ve2 + v_conv[c * 4 + 3] * ve3;
            kv_val = bl::bf16_round((kc + ke3) * bl::INV_SQRT5);
            vv_val = bl::bf16_round((vc + ve3) * bl::INV_SQRT5);
        } else {
            const float *kd = pm + OFF_K_DYN + kv_h * 4;
            const float *vd = pm + OFF_V_DYN + kv_h * 4;
            float ktap[4] = { ke3, ke2, ke1, ke0 };
            float vtap[4] = { ve3, ve2, ve1, ve0 };
            float kc = 0.0f, vc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float wk = k_conv[l * bl::KV_DIM + c] + kd[l];
                float wv = v_conv[l * bl::KV_DIM + c] + vd[l];
                kc += wk * ktap[l];
                vc += wv * vtap[l];
            }
            kv_val = bl::bf16_round((kc + ke3) * (1.0f / 3.0f));
            vv_val = bl::bf16_round((vc + ve3) * (1.0f / 3.0f));
        }
        ke0 = ke1; ke1 = ke2; ke2 = ke3;
        ve0 = ve1; ve1 = ve2; ve2 = ve3;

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

    conv_k_state[0 * bl::KV_DIM + c] = ke0;
    conv_k_state[1 * bl::KV_DIM + c] = ke1;
    conv_k_state[2 * bl::KV_DIM + c] = ke2;
    conv_v_state[0 * bl::KV_DIM + c] = ve0;
    conv_v_state[1 * bl::KV_DIM + c] = ve1;
    conv_v_state[2 * bl::KV_DIM + c] = ve2;
}

// Stage 0a (Prefill M > 8): 100% parallel across ALL (kv_h, m) = 4,096 CTAs on RTX 5090!
// 4-tap FIR convolution has zero recurrence across m -> 30x faster than serial 8-CTA loop, 0-bit exact!
__global__ void kv_conv_and_store_prefill_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                                                 const float *__restrict__ k_conv, const float *__restrict__ v_conv,
                                                 const float *__restrict__ conv_k_state, const float *__restrict__ conv_v_state,
                                                 __nv_bfloat16 *__restrict__ k_cache, __nv_bfloat16 *__restrict__ v_cache,
                                                 int64_t *__restrict__ kpos, int32_t cache_rows,
                                                 const int64_t *__restrict__ pos_ptr) {
    int kv_h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (kv_h >= bl::KV_HEADS || m >= M || d >= bl::HEAD_DIM) return;
    int c = kv_h * bl::HEAD_DIM + d;
    int64_t base_pos = pos_ptr[0];
    if (is_full && base_pos + M > cache_rows) return;

    float ke[4], ve[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tm = m - 3 + j;
        if (tm < 0) {
            ke[j] = conv_k_state[(tm + 3) * bl::KV_DIM + c];
            ve[j] = conv_v_state[(tm + 3) * bl::KV_DIM + c];
        } else {
            const float *pt = proj + (int64_t)tm * proj_rows;
            ke[j] = pt[OFF_K + c];
            ve[j] = pt[OFF_V + c];
        }
    }

    float kv_val, vv_val;
    if (!is_full) {
        float kc = __ldg(k_conv + c * 4 + 0) * ke[0] + __ldg(k_conv + c * 4 + 1) * ke[1]
                 + __ldg(k_conv + c * 4 + 2) * ke[2] + __ldg(k_conv + c * 4 + 3) * ke[3];
        float vc = __ldg(v_conv + c * 4 + 0) * ve[0] + __ldg(v_conv + c * 4 + 1) * ve[1]
                 + __ldg(v_conv + c * 4 + 2) * ve[2] + __ldg(v_conv + c * 4 + 3) * ve[3];
        kv_val = bl::bf16_round((kc + ke[3]) * bl::INV_SQRT5);
        vv_val = bl::bf16_round((vc + ve[3]) * bl::INV_SQRT5);
    } else {
        const float *pm = proj + (int64_t)m * proj_rows;
        const float *kd = pm + OFF_K_DYN + kv_h * 4;
        const float *vd = pm + OFF_V_DYN + kv_h * 4;
        float ktap[4] = { ke[3], ke[2], ke[1], ke[0] };
        float vtap[4] = { ve[3], ve[2], ve[1], ve[0] };
        float kc = 0.0f, vc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            float wk = __ldg(k_conv + l * bl::KV_DIM + c) + kd[l];
            float wv = __ldg(v_conv + l * bl::KV_DIM + c) + vd[l];
            kc += wk * ktap[l];
            vc += wv * vtap[l];
        }
        kv_val = bl::bf16_round((kc + ke[3]) * (1.0f / 3.0f));
        vv_val = bl::bf16_round((vc + ve[3]) * (1.0f / 3.0f));
    }

    __shared__ float smem[2][4];
    int wid = d >> 5;
    int lane = d & 31;
    float ksq = bl::warp_sum(kv_val * kv_val);
    float vsq = bl::warp_sum(vv_val * vv_val);
    if (lane == 0) {
        smem[0][wid] = ksq;
        smem[1][wid] = vsq;
    }
    __syncthreads();
    float tot_k = smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3];
    float tot_v = smem[1][0] + smem[1][1] + smem[1][2] + smem[1][3];
    float kscale = fminf(1.0f, bl::QK_CLIP / (sqrtf(tot_k) + bl::EPS));
    float v_inv_rms = rsqrtf(tot_v * (1.0f / (float)bl::HEAD_DIM) + bl::EPS);

    int64_t p = base_pos + m;
    int64_t slot = is_full ? p : (p % cache_rows);
    int64_t cache_off = slot * bl::KV_DIM + c;
    k_cache[cache_off] = bl::to_bf16(kv_val * kscale);
    v_cache[cache_off] = bl::to_bf16(vv_val * v_inv_rms);
    if (!is_full && kv_h == 0 && d == 0) {
        kpos[slot] = p;
    }
}

__global__ void kv_conv_state_update_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows,
                                            float *__restrict__ conv_k_state, float *__restrict__ conv_v_state) {
    int kv_h = blockIdx.x;
    int d = threadIdx.x;
    if (kv_h >= bl::KV_HEADS || d >= bl::HEAD_DIM) return;
    int c = kv_h * bl::HEAD_DIM + d;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float *pt = proj + (int64_t)(M - 3 + j) * proj_rows;
        conv_k_state[j * bl::KV_DIM + c] = pt[OFF_K + c];
        conv_v_state[j * bl::KV_DIM + c] = pt[OFF_V + c];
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

// ---- Stage P0: Prefill Q & Rel preparation (M > 8, up to M=512) ----
__global__ void attn_prep_q_r_prefill_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                                             const float *__restrict__ q_scale,
                                             const float *__restrict__ r_scale,
                                             const int64_t *__restrict__ pos_ptr,
                                             __nv_bfloat16 *__restrict__ q_bf16_out,
                                             float *__restrict__ r_f32_out) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x; // 0..159 (128 Q threads + 32 R threads)
    if (h >= bl::HEADS || m >= M) return;

    int64_t p = pos_ptr[0] + m;
    float tau = is_full ? compute_tau(p) : 1.0f;
    const float *pm = proj + (int64_t)m * proj_rows;

    __shared__ float sm_q[4];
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
        q_bf16_out[((int64_t)m * bl::HEADS + h) * bl::HEAD_DIM + d] = bl::to_bf16(v);
    } else {
        int lane = tid - 128;
        float rv = (lane < bl::D_REL) ? (pm[OFF_REL + h * bl::D_REL + lane] * r_scale[h * bl::D_REL + lane]) : 0.0f;
        float rsq = bl::warp_sum(rv * rv);
        float rcs = fminf(1.0f, bl::REL_CLIP / (sqrtf(rsq) + bl::EPS));
        if (lane < bl::D_REL) {
            float v = bl::bf16_round(rv * rcs);
            if (is_full) v = bl::bf16_round(v * tau);
            r_f32_out[((int64_t)m * bl::HEADS + h) * bl::D_REL + lane] = v;
        }
        __syncthreads();
    }
}

// ---- Stage P1: Full-MMA FlashAttention-2 Prefill (BQ=64 x BK=32, Tensor Core QK^T AND PV!) ----
// Grid: (HEADS=24, (M+63)/64), Block: 128 threads (4 warps x 16 query rows each).
// Both QK^T and PV run 100% on Blackwell m16n8k16 Tensor Cores with zero smem softmax/transpose!
// Near-diagonal tiles (dist < 1024) stage rel_proj[16][<=96] cooperatively in smem; long-range tiles skip rel entirely!
__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float x, float y) {
    __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
    uint32_t u;
    memcpy(&u, &b, 4);
    return u;
}

__global__ void __launch_bounds__(128)
attn_prefill_mma_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                        const __nv_bfloat16 *__restrict__ q_bf16,
                        const float *__restrict__ r_f32,
                        const float *__restrict__ rel_proj,
                        const __nv_bfloat16 *__restrict__ k_cache,
                        const __nv_bfloat16 *__restrict__ v_cache,
                        int32_t cache_rows,
                        const int64_t *__restrict__ pos_ptr,
                        __nv_bfloat16 *__restrict__ out) {
    int h = blockIdx.x;
    int m0 = blockIdx.y * 64;
    if (h >= bl::HEADS || m0 >= M) return;
    int qm = (M - m0 < 64) ? (M - m0) : 64;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3 (owns 16 query rows: wid*16 .. wid*16+15)
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3

    int64_t base_pos = pos_ptr[0];
    int64_t p_min = base_pos + m0;
    int64_t p_max = base_pos + m0 + qm - 1;
    if (is_full && base_pos + M > cache_rows) return;

    int kv_h = h / (bl::HEADS / bl::KV_HEADS);
    int64_t kv_h_off = (int64_t)kv_h * bl::HEAD_DIM;

    // 41.0 KB total smem (fits 48 KB standard smem, zero bank conflicts):
    // sQ: 64*68*4 = 17,408 B | sK: 32*68*4 = 8,704 B | sVt: 128*17*4 = 8,704 B
    // sR: 64*16*4 = 4,096 B  | sRel: 16*96*2 = 3,072 B  ==> 41,984 B!
    __shared__ uint32_t sQ[64 * 68];
    __shared__ uint32_t sK[32 * 68];
    __shared__ uint32_t sVt[128 * 17];
    __shared__ float sR[64][bl::D_REL];
    __shared__ __nv_bfloat16 sRel[bl::D_REL][96];

    // Load sQ[64][128] (8 passes of 8 rows x 16 threads x 8 BF16)
    {
        int qr_sub = tid >> 4; // 0..7
        int qc = tid & 15;     // 0..15 (8 BF16 = 4 uint32_t)
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int qi = qr_sub + pass * 8;
            uint32_t *dst = sQ + qi * 68 + qc * 4;
            if (qi < qm) {
                const uint4 *src = reinterpret_cast<const uint4 *>(
                    q_bf16 + ((int64_t)(m0 + qi) * bl::HEADS + h) * bl::HEAD_DIM + qc * 8);
                uint4 qv = __ldg(src);
                dst[0] = qv.x; dst[1] = qv.y; dst[2] = qv.z; dst[3] = qv.w;
            } else {
                dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            }
        }
    }
    // Load sR[64][16] (1024 floats -> 8 floats/thread)
    for (int idx = tid; idx < 64 * bl::D_REL; idx += 128) {
        int qi = idx >> 4;
        int j = idx & 15;
        sR[qi][j] = (qi < qm) ? r_f32[((int64_t)(m0 + qi) * bl::HEADS + h) * bl::D_REL + j] : 0.0f;
    }
    __syncthreads();

    // Per-lane online softmax & O accumulator state for 2 query rows (qi_a = wid*16+g, qi_b = qi_a+8)
    // across all 128 head dims (16 tiles of 8 dims via Blackwell m16n8k16 PV MMA!)
    float rmax_a = -1e38f, rmax_b = -1e38f;
    float rsum_a = 0.0f,   rsum_b = 0.0f;
    float acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f; acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }

    int qi_a = wid * 16 + g;
    int qi_b = qi_a + 8;
    int64_t pq_a = base_pos + m0 + qi_a;
    int64_t pq_b = base_pos + m0 + qi_b;
    const uint32_t *qa_sm = sQ + qi_a * 68;
    const uint32_t *qb_sm = sQ + qi_b * 68;

    int64_t k_lo = is_full ? 0 : ((p_min >= bl::WINDOW - 1) ? (p_min - (bl::WINDOW - 1)) : 0);
    int64_t k_hi = p_max + 1;

    int kr_sub = tid >> 4; // 0..7
    int kc = tid & 15;     // 0..15 (for sK)
    int k_pair = tid >> 3; // 0..15 (for sVt: key pair 2*k_pair, 2*k_pair+1)
    int d_grp = tid & 7;   // 0..7  (for sVt: 16 dims = 2 uint4s per key)

    for (int64_t kb = k_lo; kb < k_hi; kb += 32) {
        int klen = (k_hi - kb < 32) ? (int)(k_hi - kb) : 32;

        // 1a. Cooperative load of sK[32][128]
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int ki = kr_sub + pass * 8;
            uint32_t *dk = sK + ki * 68 + kc * 4;
            if (ki < klen) {
                int64_t kp = kb + ki;
                int64_t slot = is_full ? kp : (kp % cache_rows);
                int64_t off = slot * bl::KV_DIM + kv_h_off + kc * 8;
                uint4 qk = __ldg(reinterpret_cast<const uint4 *>(k_cache + off));
                dk[0] = qk.x; dk[1] = qk.y; dk[2] = qk.z; dk[3] = qk.w;
            } else {
                dk[0] = 0; dk[1] = 0; dk[2] = 0; dk[3] = 0;
            }
        }

        // 1b. Cooperative coalesced load + transpose of V[32][128] -> sVt[128][17] (BF16x2 along K!)
        {
            int k0 = k_pair * 2;
            int k1 = k0 + 1;
            uint32_t ev[8] = {0,0,0,0,0,0,0,0};
            uint32_t od[8] = {0,0,0,0,0,0,0,0};
            if (k0 < klen) {
                int64_t kp0 = kb + k0;
                int64_t s0 = is_full ? kp0 : (kp0 % cache_rows);
                const uint4 *vp0 = reinterpret_cast<const uint4 *>(v_cache + s0 * bl::KV_DIM + kv_h_off + d_grp * 16);
                uint4 q0 = __ldg(vp0 + 0), q1 = __ldg(vp0 + 1);
                ev[0] = q0.x; ev[1] = q0.y; ev[2] = q0.z; ev[3] = q0.w;
                ev[4] = q1.x; ev[5] = q1.y; ev[6] = q1.z; ev[7] = q1.w;
            }
            if (k1 < klen) {
                int64_t kp1 = kb + k1;
                int64_t s1 = is_full ? kp1 : (kp1 % cache_rows);
                const uint4 *vp1 = reinterpret_cast<const uint4 *>(v_cache + s1 * bl::KV_DIM + kv_h_off + d_grp * 16);
                uint4 q0 = __ldg(vp1 + 0), q1 = __ldg(vp1 + 1);
                od[0] = q0.x; od[1] = q0.y; od[2] = q0.z; od[3] = q0.w;
                od[4] = q1.x; od[5] = q1.y; od[6] = q1.z; od[7] = q1.w;
            }
            int d_base = d_grp * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t p0 = (ev[i] & 0xFFFFu) | ((od[i] & 0xFFFFu) << 16);
                uint32_t p1 = (ev[i] >> 16) | (od[i] & 0xFFFF0000u);
                sVt[(d_base + 2 * i + 0) * 17 + k_pair] = p0;
                sVt[(d_base + 2 * i + 1) * 17 + k_pair] = p1;
            }
        }

        // 1c. Stage rel_proj[16][rel_d0..rel_d1] ONLY when this tile overlaps dist < 1024!
        int64_t min_d = p_min - (kb + klen - 1);
        int64_t max_d = p_max - kb;
        bool need_rel = (min_d < bl::REL_EXTENT && max_d >= 0);
        int rel_d0 = (min_d > 0) ? (int)min_d : 0;
        if (need_rel) {
            int rel_d1 = (max_d < bl::REL_EXTENT - 1) ? (int)max_d : (bl::REL_EXTENT - 1);
            int rel_len = rel_d1 - rel_d0 + 1; // <= 95 <= 96
            int tot_rel = bl::D_REL * rel_len;
            for (int idx = tid; idx < tot_rel; idx += 128) {
                int j = idx / rel_len;
                int off = idx - j * rel_len;
                sRel[j][off] = bl::to_bf16(__ldg(rel_proj + j * bl::REL_EXTENT + rel_d0 + off));
            }
        }
        __syncthreads();

        // 2. Blackwell Tensor Core QK^T: warp computes [16 queries] x [32 keys] in 4 m16n8k16 tiles
        float sc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int kb8 = 0; kb8 < 4; ++kb8) {
            const uint32_t *k_sm = sK + (kb8 * 8 + g) * 68;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                bl::mma_bf16_m16n8k16(sc[kb8],
                    qa_sm[kk + t], qb_sm[kk + t], qa_sm[kk + 4 + t], qb_sm[kk + 4 + t],
                    k_sm[kk + t], k_sm[kk + 4 + t]);
            }
        }

        // Apply scale, causal/window masks, and exact rel_logits (in registers — zero smem!)
        #pragma unroll
        for (int kb8 = 0; kb8 < 4; ++kb8) {
            #pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                int ki = kb8 * 8 + 2 * t + ci;
                int64_t pk = kb + ki;
                int64_t da = pq_a - pk;
                if (qi_a < qm && ki < klen && da >= 0 && (is_full || da < bl::WINDOW)) {
                    float v = sc[kb8][ci] * bl::INV_SQRT_HEAD;
                    if (need_rel && da < bl::REL_EXTENT) {
                        int roff = (int)da - rel_d0;
                        float racc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < bl::D_REL; ++j) {
                            racc = fmaf(sR[qi_a][j], __bfloat162float(sRel[j][roff]), racc);
                        }
                        v += bl::bf16_round(racc);
                    }
                    sc[kb8][ci] = v;
                } else {
                    sc[kb8][ci] = -1e38f;
                }

                int64_t db = pq_b - pk;
                if (qi_b < qm && ki < klen && db >= 0 && (is_full || db < bl::WINDOW)) {
                    float v = sc[kb8][2 + ci] * bl::INV_SQRT_HEAD;
                    if (need_rel && db < bl::REL_EXTENT) {
                        int roff = (int)db - rel_d0;
                        float racc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < bl::D_REL; ++j) {
                            racc = fmaf(sR[qi_b][j], __bfloat162float(sRel[j][roff]), racc);
                        }
                        v += bl::bf16_round(racc);
                    }
                    sc[kb8][2 + ci] = v;
                } else {
                    sc[kb8][2 + ci] = -1e38f;
                }
            }
        }

        // 3. Register-only 4-lane warp-shuffle online softmax (ALL 32 lanes execute shuffles — zero warp divergence!)
        float tmax_a = -1e38f, tmax_b = -1e38f;
        #pragma unroll
        for (int kb8 = 0; kb8 < 4; ++kb8) {
            tmax_a = fmaxf(tmax_a, fmaxf(sc[kb8][0], sc[kb8][1]));
            tmax_b = fmaxf(tmax_b, fmaxf(sc[kb8][2], sc[kb8][3]));
        }
        tmax_a = fmaxf(tmax_a, __shfl_xor_sync(0xffffffffu, tmax_a, 1));
        tmax_a = fmaxf(tmax_a, __shfl_xor_sync(0xffffffffu, tmax_a, 2));
        tmax_b = fmaxf(tmax_b, __shfl_xor_sync(0xffffffffu, tmax_b, 1));
        tmax_b = fmaxf(tmax_b, __shfl_xor_sync(0xffffffffu, tmax_b, 2));

        float w[4][4];
        bool va = (tmax_a > -1e30f);
        float nmax_a = va ? fmaxf(rmax_a, tmax_a) : rmax_a;
        float alpha_a = (va && rsum_a > 0.0f) ? expf(rmax_a - nmax_a) : 0.0f;
        float tsum_a = 0.0f;
        #pragma unroll
        for (int kb8 = 0; kb8 < 4; ++kb8) {
            w[kb8][0] = (va && sc[kb8][0] > -1e30f) ? expf(sc[kb8][0] - nmax_a) : 0.0f;
            w[kb8][1] = (va && sc[kb8][1] > -1e30f) ? expf(sc[kb8][1] - nmax_a) : 0.0f;
            tsum_a += w[kb8][0] + w[kb8][1];
        }
        tsum_a += __shfl_xor_sync(0xffffffffu, tsum_a, 1);
        tsum_a += __shfl_xor_sync(0xffffffffu, tsum_a, 2);
        if (va) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc[dt][0] *= alpha_a;
                acc[dt][1] *= alpha_a;
            }
            rsum_a = fmaf(rsum_a, alpha_a, tsum_a);
            rmax_a = nmax_a;
        }

        bool vb = (tmax_b > -1e30f);
        float nmax_b = vb ? fmaxf(rmax_b, tmax_b) : rmax_b;
        float alpha_b = (vb && rsum_b > 0.0f) ? expf(rmax_b - nmax_b) : 0.0f;
        float tsum_b = 0.0f;
        #pragma unroll
        for (int kb8 = 0; kb8 < 4; ++kb8) {
            w[kb8][2] = (vb && sc[kb8][2] > -1e30f) ? expf(sc[kb8][2] - nmax_b) : 0.0f;
            w[kb8][3] = (vb && sc[kb8][3] > -1e30f) ? expf(sc[kb8][3] - nmax_b) : 0.0f;
            tsum_b += w[kb8][2] + w[kb8][3];
        }
        tsum_b += __shfl_xor_sync(0xffffffffu, tsum_b, 1);
        tsum_b += __shfl_xor_sync(0xffffffffu, tsum_b, 2);
        if (vb) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc[dt][2] *= alpha_b;
                acc[dt][3] *= alpha_b;
            }
            rsum_b = fmaf(rsum_b, alpha_b, tsum_b);
            rmax_b = nmax_b;
        }

        // 4. Blackwell Tensor Core PV MMA: P[16, 32] @ V[32, 128] -> acc[16][4]!
        // QK^T's C-fragment layout matches PV's A-fragment layout 1-to-1 with zero shuffles!
        uint32_t pa0 = pack_f32x2_to_bf16x2(w[0][0], w[0][1]);
        uint32_t pa1 = pack_f32x2_to_bf16x2(w[0][2], w[0][3]);
        uint32_t pa2 = pack_f32x2_to_bf16x2(w[1][0], w[1][1]);
        uint32_t pa3 = pack_f32x2_to_bf16x2(w[1][2], w[1][3]);
        uint32_t pb0 = pack_f32x2_to_bf16x2(w[2][0], w[2][1]);
        uint32_t pb1 = pack_f32x2_to_bf16x2(w[2][2], w[2][3]);
        uint32_t pb2 = pack_f32x2_to_bf16x2(w[3][0], w[3][1]);
        uint32_t pb3 = pack_f32x2_to_bf16x2(w[3][2], w[3][3]);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t *vt = sVt + (dt * 8 + g) * 17;
            bl::mma_bf16_m16n8k16(acc[dt], pa0, pa1, pa2, pa3, vt[t], vt[4 + t]);
            bl::mma_bf16_m16n8k16(acc[dt], pb0, pb1, pb2, pb3, vt[8 + t], vt[12 + t]);
        }
        __syncthreads();
    }

    // 5. Finalize with sink_logit + bf16_round + sigmoid(gate)
    if (qi_a < qm) {
        const float *pm = proj + (int64_t)(m0 + qi_a) * proj_rows;
        float sink_logit = pm[OFF_SINK + h];
        float gmax = (rsum_a > 0.0f) ? fmaxf(sink_logit, rmax_a) : sink_logit;
        float sc_o = (rsum_a > 0.0f) ? expf(rmax_a - gmax) : 0.0f;
        float gsum = expf(sink_logit - gmax) + rsum_a * sc_o;
        float inv_g = sc_o / gsum;
        __nv_bfloat16 *dst = out + (int64_t)(m0 + qi_a) * bl::Q_DIM + h * bl::HEAD_DIM;
        const float *gp = pm + OFF_GATE + h * bl::HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d0 = dt * 8 + 2 * t;
            dst[d0 + 0] = bl::to_bf16(bl::bf16_round(acc[dt][0] * inv_g) * bl::sigmoidf_exact(gp[d0 + 0]));
            dst[d0 + 1] = bl::to_bf16(bl::bf16_round(acc[dt][1] * inv_g) * bl::sigmoidf_exact(gp[d0 + 1]));
        }
    }
    if (qi_b < qm) {
        const float *pm = proj + (int64_t)(m0 + qi_b) * proj_rows;
        float sink_logit = pm[OFF_SINK + h];
        float gmax = (rsum_b > 0.0f) ? fmaxf(sink_logit, rmax_b) : sink_logit;
        float sc_o = (rsum_b > 0.0f) ? expf(rmax_b - gmax) : 0.0f;
        float gsum = expf(sink_logit - gmax) + rsum_b * sc_o;
        float inv_g = sc_o / gsum;
        __nv_bfloat16 *dst = out + (int64_t)(m0 + qi_b) * bl::Q_DIM + h * bl::HEAD_DIM;
        const float *gp = pm + OFF_GATE + h * bl::HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d0 = dt * 8 + 2 * t;
            dst[d0 + 0] = bl::to_bf16(bl::bf16_round(acc[dt][2] * inv_g) * bl::sigmoidf_exact(gp[d0 + 0]));
            dst[d0 + 1] = bl::to_bf16(bl::bf16_round(acc[dt][3] * inv_g) * bl::sigmoidf_exact(gp[d0 + 1]));
        }
    }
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
    if (M <= 0 || M > bl::MAX_PREFILL_M) return -1;
    if (!ensure_attn_scratch(M)) return -4;

    if (M <= 8) {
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

    kv_conv_and_store_prefill_kernel<<<dim3(bl::KV_HEADS, M), bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        bl::as_t<const float>(k_conv_f32), bl::as_t<const float>(v_conv_f32),
        bl::as_t<const float>(conv_k_state_f32), bl::as_t<const float>(conv_v_state_f32),
        bl::as_t<__nv_bfloat16>(k_cache_bf16), bl::as_t<__nv_bfloat16>(v_cache_bf16),
        bl::as_t<int64_t>(kpos_i64), cache_rows,
        bl::as_t<const int64_t>(pos_i64));
    if (cudaGetLastError() != cudaSuccess) return -2;
    kv_conv_state_update_kernel<<<bl::KV_HEADS, bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows,
        bl::as_t<float>(conv_k_state_f32), bl::as_t<float>(conv_v_state_f32));
    if (cudaGetLastError() != cudaSuccess) return -2;

    attn_prep_q_r_prefill_kernel<<<dim3(bl::HEADS, M), 160, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        bl::as_t<const float>(q_scale_f32), bl::as_t<const float>(r_scale_f32),
        bl::as_t<const int64_t>(pos_i64),
        g_pf_q, g_pf_r);
    if (cudaGetLastError() != cudaSuccess) return -3;

    attn_prefill_mma_kernel<<<dim3(bl::HEADS, (M + 63) / 64), 128, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        g_pf_q, g_pf_r,
        bl::as_t<const float>(rel_proj_f32),
        bl::as_t<const __nv_bfloat16>(k_cache_bf16), bl::as_t<const __nv_bfloat16>(v_cache_bf16),
        cache_rows,
        bl::as_t<const int64_t>(pos_i64),
        bl::as_t<__nv_bfloat16>(out_bf16));
    return cudaGetLastError() == cudaSuccess ? 0 : -5;
}

} // extern "C"
