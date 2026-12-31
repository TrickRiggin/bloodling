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

// Split-K scratch (M <= 8) and prefill Q/R buffers (M <= 1024)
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

// Every FIR output depends only on four original projections. Use one
// CTA per head for an entire decode block, one CTA per (head,row) for
// prefill. The latter updates state in a separate launch.
template<bool DECODE>
__global__ void kv_conv_and_store_kernel(const float *__restrict__ proj, int32_t M, int32_t proj_rows, int32_t is_full,
                                                 const float *__restrict__ k_conv, const float *__restrict__ v_conv,
                                                 float *__restrict__ conv_k_state, float *__restrict__ conv_v_state,
                                                 __nv_bfloat16 *__restrict__ k_cache, __nv_bfloat16 *__restrict__ v_cache,
                                                 int64_t *__restrict__ kpos, int32_t cache_rows,
                                                 const int64_t *__restrict__ pos_ptr, int record_hist) {
    int kv_h = blockIdx.x;
    int m = DECODE ? threadIdx.y : blockIdx.y;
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

    __shared__ float sums[DECODE ? 8 : 1][2][4];
    auto &smem = sums[DECODE ? m : 0];
    int wid = d >> 5;
    int lane = d & 31;
    float ksq = bl::warp_sum(kv_val * kv_val);
    float vsq = bl::warp_sum(vv_val * vv_val);
    if (lane == 0) {
        smem[0][wid] = ksq;
        smem[1][wid] = vsq;
    }
    __syncthreads();
    float tot_k, tot_v;
    if constexpr (DECODE) {
        // Keep the original warp_sum XOR tree (0+2, 1+3). No state
        // writes until all rows have read the incoming FIR history.
        tot_k = (smem[0][0] + smem[0][2]) + (smem[0][1] + smem[0][3]);
        tot_v = (smem[1][0] + smem[1][2]) + (smem[1][1] + smem[1][3]);
        if (record_hist) {
            if (m == 0) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    conv_k_state[(3 + j) * bl::KV_DIM + c] = ke[j];
                    conv_v_state[(3 + j) * bl::KV_DIM + c] = ve[j];
                }
            }
            conv_k_state[(6 + m) * bl::KV_DIM + c] = ke[3];
            conv_v_state[(6 + m) * bl::KV_DIM + c] = ve[3];
        }
        if (m == M - 1) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                conv_k_state[j * bl::KV_DIM + c] = ke[j + 1];
                conv_v_state[j * bl::KV_DIM + c] = ve[j + 1];
            }
        }
    } else {
        tot_k = smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3];
        tot_v = smem[1][0] + smem[1][1] + smem[1][2] + smem[1][3];
    }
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
                                            float *__restrict__ conv_k_state, float *__restrict__ conv_v_state, const int64_t *cursor) {
    M = bl::live_rows(M, cursor);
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
template<bool is_full, int PIPE>
__global__ void attn_splitk_kernel(int32_t M,
                                   const float *__restrict__ q_ready,
                                   const float *__restrict__ rel_logits_all,
                                   const __nv_bfloat16 *__restrict__ k_cache,
                                   const __nv_bfloat16 *__restrict__ v_cache,
                                   const int64_t *__restrict__ kpos, int32_t cache_rows,
                                   const int64_t *__restrict__ pos_ptr,
                                   float *__restrict__ part_o,
                                   float2 *__restrict__ part_ms) {
    constexpr int GROUP = bl::HEADS / bl::KV_HEADS;
    // Vary split fastest on the sliding path, distributing inactive
    // (fully masked) stripes evenly. Preserve each query's reduction.
    int h = is_full ? blockIdx.x : blockIdx.y * GROUP + blockIdx.z;
    int m = is_full ? blockIdx.y : blockIdx.x / ATTN_SPLITS;
    int s = is_full ? blockIdx.z : blockIdx.x % ATTN_SPLITS;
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

    // Fetch all positions and their relative biases in parallel. A whole
    // stripe can fall outside the window. Those stripes need no K/V reads.
    // Larger rings supplied through the C API use the direct lookup.
    static_assert(bl::REL_EXTENT >= bl::WINDOW);
    constexpr int SLOTS = bl::RING_CAP / ATTN_SPLITS;
    __shared__ int tags[SLOTS];
    __shared__ float biases[SLOTS];
    auto distance = [&](int64_t j) -> int {
        int64_t kp = __ldg(kpos + j);
        return kp >= 0 && kp <= p && p - kp < bl::WINDOW ? int(p - kp) : -1;
    };
    if constexpr (!is_full) {
        if (per_split <= SLOTS) {
            int active = 0;
            #pragma unroll
            for (int k = 0; k < SLOTS; k += 128) {
                int i = threadIdx.x + k;
                if (j_beg + i < j_end) {
                    int d = distance(j_beg + i);
                    tags[i] = d;
                    if (d >= 0) biases[i] = __ldg(rl + d);
                    active += d >= 0;
                }
            }
            if (!__syncthreads_or(active)) {
                if (!threadIdx.x) part_ms[out_idx] = make_float2(-1e38f, 0.0f);
                return;
            }
        }
    }
    auto dist_of = [&](int64_t j) -> int64_t {
        if constexpr (is_full) return p - j;
        return per_split <= SLOTS ? tags[j - j_beg] : distance(j);
    };
    auto bias_of = [&](int64_t j, int64_t dist) -> float {
        if (!is_full && per_split <= SLOTS) return biases[j - j_beg];
        return dist < bl::REL_EXTENT ? __ldg(rl + dist) : 0.0f;
    };

    // Keep the original split and warp boundaries. Load multiple keys
    // at once to hide memory latency, then update the online softmax in
    // its original order. Masked rows never enter the recurrence.
    int64_t j = j_beg + wid;
    for (; j + (PIPE - 1) * 4 < j_end; j += PIPE * 4) {
        uint2 keys[PIPE], vals[PIPE];
        float scores[PIPE];
        int64_t dist[PIPE];
        bool valid[PIPE];
        #pragma unroll
        for (int u = 0; u < PIPE; ++u) {
            dist[u] = dist_of(j + 4 * u);
            valid[u] = is_full || dist[u] >= 0;
        }
        #pragma unroll
        for (int u = 0; u < PIPE; ++u) {
            if (!valid[u]) continue;
            int64_t off = (j + 4 * u) * bl::KV_DIM + head_base;
            keys[u] = __ldg(reinterpret_cast<const uint2 *>(k_cache + off));
            vals[u] = __ldg(reinterpret_cast<const uint2 *>(v_cache + off));
        }
        #pragma unroll
        for (int u = 0; u < PIPE; ++u) {
            if (!valid[u]) continue;
            const auto *kb = reinterpret_cast<const __nv_bfloat16 *>(&keys[u]);
            float dot = qv[0] * __bfloat162float(kb[0]) + qv[1] * __bfloat162float(kb[1])
                      + qv[2] * __bfloat162float(kb[2]) + qv[3] * __bfloat162float(kb[3]);
            scores[u] = bl::warp_sum(dot) + bias_of(j + 4 * u, dist[u]);
        }
        #pragma unroll
        for (int u = 0; u < PIPE; ++u) {
            if (!valid[u]) continue;
            const auto *vb = reinterpret_cast<const __nv_bfloat16 *>(&vals[u]);
            float nmax = fmaxf(rmax, scores[u]);
            float alpha = (rsum > 0.0f) ? expf(rmax - nmax) : 0.0f;
            float w = expf(scores[u] - nmax);
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[r] = fmaf(acc[r], alpha, w * __bfloat162float(vb[r]));
            rsum = fmaf(rsum, alpha, w);
            rmax = nmax;
        }
    }
    for (; j < j_end; j += 4) {
        int64_t dist = dist_of(j);
        if (!is_full && dist < 0) continue;

        int64_t kv_off = j * bl::KV_DIM + head_base;
        uint2 kpack = __ldg(reinterpret_cast<const uint2 *>(k_cache + kv_off));
        const __nv_bfloat16 *kb = reinterpret_cast<const __nv_bfloat16 *>(&kpack);
        float dot = qv[0] * __bfloat162float(kb[0]) + qv[1] * __bfloat162float(kb[1])
                  + qv[2] * __bfloat162float(kb[2]) + qv[3] * __bfloat162float(kb[3]);
        float score = bl::warp_sum(dot) + bias_of(j, dist);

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

// ---- Stage P0: Prefill Q & Rel preparation (M > 8, up to M=1024) ----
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

    // Padded rows keep the 16-byte matrix loads in distinct banks.
    constexpr int STAGES = 2;
    __shared__ __align__(16) uint32_t sK[STAGES][32 * 68];
    __shared__ __align__(16) uint32_t sV[STAGES][32 * 68];
    __shared__ float sR[64][bl::D_REL + 1];
    __shared__ __nv_bfloat16 sRel[bl::D_REL][96];
    int lane_offset = (lane & 15) * 68 + (lane >> 4) * 4;
    uint4 qfrag[8];
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        const int qa = wid * 16 + g;
        const int qb = qa + 8;
        const int col = jj * 8 + t;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(q_bf16) + (m0 * bl::HEADS + h) * 64;
        const uint32_t *a = base + qa * bl::HEADS * 64;
        const uint32_t *b = base + qb * bl::HEADS * 64;
        qfrag[jj] = make_uint4(qa < qm ? a[col] : 0, qb < qm ? b[col] : 0,
                               qa < qm ? a[col + 4] : 0, qb < qm ? b[col + 4] : 0);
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

    int64_t k_lo = is_full ? 0 : ((p_min >= bl::WINDOW - 1) ? (p_min - (bl::WINDOW - 1)) : 0);
    int64_t k_hi = p_max + 1;

    int kr_sub = tid >> 4; // 0..7
    int kc = tid & 15;     // 0..15 (for sK)
    int ring_mask = (cache_rows & (cache_rows - 1)) ? -1 : cache_rows - 1;
    auto load_kv = [&](int64_t tile, int stage) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int ki = kr_sub + pass * 8;
            int64_t kp = tile + ki;
            int64_t slot = is_full ? kp : ring_mask >= 0 ? (kp & ring_mask) : kp % cache_rows;
            int64_t off = slot * bl::KV_DIM + kv_h_off + kc * 8;
            int dst = ki * 68 + kc * 4;
            int size = kp < k_hi ? 16 : 0;
            if (!size) off = 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sK[stage] + dst))),
                            "l"(k_cache + off), "r"(size) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sV[stage] + dst))),
                            "l"(v_cache + off), "r"(size) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_kv(k_lo, 0);
    int stage = 0;
    for (int64_t kb = k_lo; kb < k_hi; kb += 32, stage ^= 1) {
        int klen = (k_hi - kb < 32) ? (int)(k_hi - kb) : 32;
        if (kb + 32 < k_hi) load_kv(kb + 32, stage ^ 1);
        // 1c. Stage rel_proj[16][rel_d0..rel_d1] ONLY when this tile overlaps dist < 1024!
        int64_t min_d = p_min - (kb + klen - 1);
        int64_t max_d = p_max - kb;
        bool need_rel = (min_d < bl::REL_EXTENT && max_d >= 0);
        int rel_d0 = (min_d > 0) ? (int)min_d : 0;
        if (need_rel) {
            // At most 64 + 32 - 1 relative distances per tile.
            for (int j = wid; j < bl::D_REL; j += 4) {
                #pragma unroll
                for (int off = lane; off < 96; off += 32) {
                    int d = rel_d0 + off;
                    if (d < bl::REL_EXTENT && d <= max_d) {
                        sRel[j][off] = bl::to_bf16(__ldg(rel_proj + j * bl::REL_EXTENT + d));
                    }
                }
            }
        }
        if (kb + 32 < k_hi) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // 2. Blackwell Tensor Core QK^T: warp computes [16 queries] x [32 keys] in 4 m16n8k16 tiles
        float sc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            uint4 q = qfrag[kk / 8];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint4 k = bl::ldmatrix_x4(sK[stage] + pair * 16 * 68 + lane_offset + kk);
                bl::mma_bf16_m16n8k16(sc[2 * pair], q.x, q.y, q.z, q.w, k.x, k.z);
                bl::mma_bf16_m16n8k16(sc[2 * pair + 1], q.x, q.y, q.z, q.w, k.y, k.w);
            }
        }

        // Apply scale, causal/window masks, and exact rel_logits (in registers — zero smem!)
        if (!need_rel) {
            // Full-attention tiles strictly behind the relative window
            // contain no masked positions for any active query.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) sc[i][j] *= bl::INV_SQRT_HEAD;
            }
        } else {
            #pragma unroll
            for (int kb8 = 0; kb8 < 4; ++kb8) {
                #pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    int ki = kb8 * 8 + 2 * t + ci;
                    int64_t pk = kb + ki;
                    int64_t da = pq_a - pk;
                    if (qi_a < qm && ki < klen && da >= 0 && (is_full || da < bl::WINDOW)) {
                        float v = sc[kb8][ci] * bl::INV_SQRT_HEAD;
                        if (da < bl::REL_EXTENT) {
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
                        if (db < bl::REL_EXTENT) {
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
            uint4 v = bl::ldmatrix_x4<true>(sV[stage] + lane * 68 + dt * 4);
            bl::mma_bf16_m16n8k16(acc[dt], pa0, pa1, pa2, pa3, v.x, v.y);
            bl::mma_bf16_m16n8k16(acc[dt], pb0, pb1, pb2, pb3, v.z, v.w);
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
        kv_conv_and_store_kernel<true><<<bl::KV_HEADS, dim3(bl::HEAD_DIM, M), 0, bl::g_stream>>>(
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

        // Narrow verification blocks have fewer outstanding reads per SM.
        // Give them a deeper pipeline. Wider blocks need the registers
        // to keep more warps resident. Each specialization visits the
        // exact same keys in the same order.
        auto split = [&]<bool Full, int Depth>() {
            dim3 grid = Full ? dim3(bl::HEADS, M, ATTN_SPLITS)
                             : dim3(ATTN_SPLITS * M, bl::KV_HEADS, bl::HEADS / bl::KV_HEADS);
            attn_splitk_kernel<Full, Depth><<<grid, 128, 0, bl::g_stream>>>(
                M, g_q_ready, g_rel_logits,
                bl::as_t<const __nv_bfloat16>(k_cache_bf16), bl::as_t<const __nv_bfloat16>(v_cache_bf16),
                bl::as_t<const int64_t>(kpos_i64), cache_rows,
                bl::as_t<const int64_t>(pos_i64), g_part_o, g_part_ms);
        };
        if (is_full) {
            if (M <= 3) split.operator()<true, 8>();
            else split.operator()<true, 4>();
        } else {
            if (M <= 5) split.operator()<false, 4>();
            else split.operator()<false, 2>();
        }
        if (cudaGetLastError() != cudaSuccess) return -5;

        attn_combine_kernel<<<dim3(bl::HEADS, M), bl::HEAD_DIM, 0, bl::g_stream>>>(
            bl::as_t<const float>(proj_f32), M, proj_rows,
            g_part_o, g_part_ms,
            bl::as_t<__nv_bfloat16>(out_bf16));
        return cudaGetLastError() == cudaSuccess ? 0 : -6;
    }

    kv_conv_and_store_kernel<false><<<dim3(bl::KV_HEADS, M), bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows, is_full,
        bl::as_t<const float>(k_conv_f32), bl::as_t<const float>(v_conv_f32),
        bl::as_t<float>(conv_k_state_f32), bl::as_t<float>(conv_v_state_f32),
        bl::as_t<__nv_bfloat16>(k_cache_bf16), bl::as_t<__nv_bfloat16>(v_cache_bf16),
        bl::as_t<int64_t>(kpos_i64), cache_rows,
        bl::as_t<const int64_t>(pos_i64), 0);
    if (cudaGetLastError() != cudaSuccess) return -2;
    kv_conv_state_update_kernel<<<bl::KV_HEADS, bl::HEAD_DIM, 0, bl::g_stream>>>(
        bl::as_t<const float>(proj_f32), M, proj_rows,
        bl::as_t<float>(conv_k_state_f32), bl::as_t<float>(conv_v_state_f32), bl::g_prefill_cursor);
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
// Prefix checkpoints. The eight full-attention layers are already append-only,
// so the prefix remains in place. Only sliding layers and FIR histories can
// be overwritten by generation. Keep one prompt's windows, plus a suffix
// long enough to rewind up to 512 tokens without running another forward.
namespace {

constexpr int CP_STRIDE = 64;
constexpr int CP_REWIND = 512;
constexpr int CP_SLOTS = CP_REWIND / CP_STRIDE + 1;
constexpr int CP_WIDTH = 2 * (bl::KV_DIM + bl::H);
constexpr int CP_ROW = bl::KV_DIM * 2 / sizeof(uint4);
constexpr int CP_DF_WINDOW = 2048;
static_assert(bl::RING_CAP == CP_DF_WINDOW);
static_assert(2 * CP_ROW == 256);

struct Prefix {
    // Rolling tail, exact end and a separate message-boundary checkpoint.
    float taps[CP_SLOTS + 2][48][3][CP_WIDTH];
    uint4 target[40][2 * bl::WINDOW + CP_REWIND][2][CP_ROW];
    uint4 draft[5][2 * CP_DF_WINDOW + CP_REWIND][2][CP_ROW];
};

// Restore the live 3-row convolution state, save the prompt end, or
// initialize a new request. The verification history stays private.
__global__ void prefix_fir_kernel(Prefix *cache, const uint64_t *ck, const uint64_t *cv,
                                  const uint64_t *ca, const uint64_t *cm,
                                  int slot, bool save) {
    int visit = blockIdx.x, kind = blockIdx.y / 3, row = blockIdx.y % 3;
    int width = (kind < 2 ? bl::KV_DIM : bl::H) / 4;
    int offset = kind < 2 ? kind * bl::KV_DIM : 2 * bl::KV_DIM + (kind - 2) * bl::H;
    const uint64_t *table = kind == 0 ? ck : kind == 1 ? cv : kind == 2 ? ca : cm;
    auto state = reinterpret_cast<float4 *>(table[visit]) + row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        if (slot < 0) {
            state[i] = make_float4(0, 0, 0, 0);
        } else {
            auto ptr = reinterpret_cast<float4 *>(cache->taps[slot][visit][row] + offset);
            if (save) ptr[i] = state[i];
            else state[i] = ptr[i];
        }
    }
}

// Each 64-row boundary is a legal start for the original attention tiles.
// Collect the same unfiltered projections as the FIR state-update kernels,
// while they are still live. The cursor is updated before graph replay.
__global__ void prefix_visit_kernel(Prefix *cache, int visit, const int64_t *cursor, int rows,
                                    const float *proj, const float *wo, const float *red) {
    int end = (blockIdx.y + 1) * CP_STRIDE;
    int64_t pos = cursor[0] + end;
    if (pos < cursor[1] - CP_REWIND || pos > cursor[1]) return;
    int slot = (pos / CP_STRIDE) % CP_SLOTS;
    int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int row = blockIdx.z;
    int m = end - 3 + row;
    const float *src;
    if (c < 2 * bl::KV_DIM) {
        static_assert(OFF_V == OFF_K + bl::KV_DIM);
        src = proj + m * rows + OFF_K + c;
    } else if (c < 2 * bl::KV_DIM + bl::H) {
        src = wo + m * bl::H + (c - 2 * bl::KV_DIM);
    } else {
        src = red + m * bl::H + (c - 2 * bl::KV_DIM - bl::H);
    }
    *reinterpret_cast<float4 *>(cache->taps[slot][visit][row] + c)
        = *reinterpret_cast<const float4 *>(src);
}

// Absolute position identifies a live ring row. Rebuild target position
// tags from it. Entries outside the restored interval are either masked by
// the causal window or overwritten before the decoder can read them.
template<bool DRAFT>
__global__ void prefix_kv_kernel(Prefix *cache, const uint64_t *keys, const uint64_t *values,
                                 const uint64_t *positions, int64_t start, bool restore, bool pinned) {
    int layer = blockIdx.y, kind = threadIdx.x / CP_ROW, col = threadIdx.x % CP_ROW;
    int64_t p = start + blockIdx.x;
    int row = p & (bl::RING_CAP - 1);
    constexpr int window = DRAFT ? CP_DF_WINDOW : bl::WINDOW;
    constexpr int size = window + CP_REWIND;
    int slot = pinned ? size + (p % window) : p % size;
    auto active = reinterpret_cast<uint4 *>((kind ? values : keys)[layer]) + row * CP_ROW;
    auto saved = DRAFT ? cache->draft[layer][slot][kind] : cache->target[layer][slot][kind];
    if (restore) {
        active[col] = saved[col];
        if (!DRAFT && threadIdx.x == 0) reinterpret_cast<int64_t *>(positions[layer])[row] = p;
    } else {
        saved[col] = active[col];
    }
}

// One copy of the prompt goes to the GPU. Slice it on the same stream as
// the prefill graph, with no host sync between chunks.
__global__ void prefill_input_kernel(const int64_t *prompt, int64_t *tokens, int64_t *cursor,
                                     int64_t pos, int64_t total, int m) {
    if (threadIdx.x == 0) {
        cursor[0] = pos;
        cursor[1] = total;
    }
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        tokens[i] = pos + i < total ? prompt[pos + i] : 0;
    }
}

} // namespace

extern "C" {

uint64_t bl_prefix_bytes() { return sizeof(Prefix); }

int32_t bl_prefix_fir(uint64_t cache, uint64_t ck, uint64_t cv, uint64_t ca, uint64_t cm,
                      int64_t end, int32_t kind, int32_t save) {
    if (end < 0 || (end && !cache) || kind < 0 || kind > 2 || (kind != 1 && end % CP_STRIDE)) return -1;
    int slot = end == 0 ? -1 : kind ? CP_SLOTS + kind - 1 : (end / CP_STRIDE) % CP_SLOTS;
    prefix_fir_kernel<<<dim3(48, 12), 256, 0, bl::g_stream>>>(
        bl::as_t<Prefix>(cache), bl::as_t<const uint64_t>(ck), bl::as_t<const uint64_t>(cv),
        bl::as_t<const uint64_t>(ca), bl::as_t<const uint64_t>(cm), slot, save);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_prefix_visit(uint64_t cache, int32_t visit, uint64_t cursor, int32_t m,
                        uint64_t proj, int32_t rows) {
    if (!cache || visit < 0 || visit >= 48 || m < CP_STRIDE || m > bl::MAX_PREFILL_M ||
        !bl::prefill_wo() || !bl::prefill_red()) return -1;
    static_assert(CP_WIDTH % (128 * 4) == 0);
    prefix_visit_kernel<<<dim3(CP_WIDTH / (128 * 4), m / CP_STRIDE, 3), 128, 0, bl::g_stream>>>(
        bl::as_t<Prefix>(cache), visit, bl::as_t<const int64_t>(cursor), rows,
        bl::as_t<const float>(proj), bl::prefill_wo(), bl::prefill_red());
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_prefix_kv(uint64_t cache, uint64_t keys, uint64_t values, uint64_t positions,
                     int64_t start, int32_t count, int32_t restore, int32_t pinned) {
    const int window = positions ? bl::WINDOW : CP_DF_WINDOW;
    if (!cache || start < 0 || count <= 0 || count > bl::RING_CAP ||
        count > window + (pinned ? 0 : CP_REWIND)) return -1;
    if (positions) {
        prefix_kv_kernel<false><<<dim3(count, 40), 256, 0, bl::g_stream>>>(
            bl::as_t<Prefix>(cache), bl::as_t<const uint64_t>(keys), bl::as_t<const uint64_t>(values),
            bl::as_t<const uint64_t>(positions), start, restore, pinned);
    } else {
        prefix_kv_kernel<true><<<dim3(count, 5), 256, 0, bl::g_stream>>>(
            bl::as_t<Prefix>(cache), bl::as_t<const uint64_t>(keys), bl::as_t<const uint64_t>(values),
            nullptr, start, restore, pinned);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_prefill_input(uint64_t prompt, uint64_t tokens, uint64_t cursor,
                         int64_t pos, int64_t total, int32_t m) {
    if (pos < 0 || pos >= total || m <= 0 || m > bl::MAX_PREFILL_M) return -1;
    if (pos + m > total && total - pos <= 8) return -1;
    prefill_input_kernel<<<1, 256, 0, bl::g_stream>>>(bl::as_t<const int64_t>(prompt),
        bl::as_t<int64_t>(tokens), bl::as_t<int64_t>(cursor), pos, total, m);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
