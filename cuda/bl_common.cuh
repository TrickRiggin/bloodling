#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

namespace bl {

// Inkling 2 Mini constants
constexpr int H = 2304;
constexpr int HEADS = 24;
constexpr int KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int Q_DIM = HEADS * HEAD_DIM;       // 3072
constexpr int KV_DIM = KV_HEADS * HEAD_DIM;   // 1024
constexpr int D_REL = 16;
constexpr int REL_EXTENT = 1024;
constexpr int WINDOW = 1024;
constexpr int MAX_PREFILL_M = 1024;
constexpr int RING_CAP = 2048; // == WINDOW (1024) + MAX_PREFILL_M (1024), power-of-2 so p % RING_CAP is p & 2047!
constexpr int EXPERTS = 128;
constexpr int TOP_K = 8;
constexpr int INTER = 1152;
constexpr int CONV_K = 4;
constexpr int GATE_RANK = 64;
constexpr int UNPADDED_VOCAB = 200058;

constexpr float EPS = 1e-6f;
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float LOG_ALPHA = 0.1f;
constexpr float LOG_FLOOR = 8192.0f;
constexpr float GATE_SOFTCAP = 4.0f;
constexpr float UP_SOFTCAP = 25.0f;
constexpr float LOGIT_SOFTCAP = 30.0f;
constexpr float ROUTE_SCALE = 8.0f;
constexpr float INV_SQRT5 = 0.44721359549995793f;
constexpr float INV_SQRT_H = 1.0f / 48.0f;          // 1 / sqrt(2304)
constexpr float INV_SQRT_HEAD = 0.08838834764831845f; // 1 / sqrt(128)

extern cudaStream_t g_stream;
extern int32_t g_spec_record;
extern cudaGraphConditionalHandle g_draft_width;
extern int64_t *g_width_out;
// Only set while recording a prefill graph. The device cursor stores
// [chunk start, real prompt end], including on padded tail replays.
extern const int64_t *g_prefill_cursor;
__device__ __forceinline__ int live_rows(int m, const int64_t *cursor) {
    if (!cursor) return m;
    int64_t remaining = cursor[1] - cursor[0];
    return remaining < m ? static_cast<int>(remaining) : m;
}

// Read-only pre-convolution scratch, live until the next transformer visit.
const float *prefill_wo();
const float *prefill_red();

inline void *as_ptr(uint64_t h) { return reinterpret_cast<void *>(static_cast<uintptr_t>(h)); }
template <typename T>
inline T *as_t(uint64_t h) { return reinterpret_cast<T *>(static_cast<uintptr_t>(h)); }
inline uint64_t to_u64(const void *p) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)); }

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ __nv_bfloat16 to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float from_bf16(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

// Blackwell sm_120a native 1-instruction hardware FP4 E2M1 pair decode (zero local memory spills!)
__device__ __forceinline__ float2 fp4x2_to_f32x2(uint32_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val & 0xFFu), __NV_E2M1);
    return __half22float2(__half2(hr));
}

// Hardware FP8 E4M3 pair decode (2 elements in 1 hardware instruction)
__device__ __forceinline__ float2 fp8x2_to_f32x2(uint32_t two_bytes) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_bytes & 0xFFFFu), __NV_E4M3);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return float(v);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {
    if (bits == 0) return 5.877471754111438e-39f; // 2^-127
    if (bits == 255) return __int_as_float(0x7fc00000);
    return __uint_as_float(static_cast<uint32_t>(bits) << 23);
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softcapf(float x, float cap) {
    return cap * tanhf(x / cap);
}

__device__ __forceinline__ uint64_t ldcs_u64(const uint64_t *p) {
    uint64_t v;
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Blackwell sm_120a L2 evict-first streaming loads (256B L2 line, L1 no-allocate)
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 ld_stream256(const void *p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 ld_u64_evict(const void *p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint16_t ld_u16_evict(const void *p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint8_t ld_u8_evict(const void *p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return static_cast<uint8_t>(v);
}

// Blackwell sm_120a 1-instruction FP8 E4M3 pair -> BF16x2 (exact!)
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t two_bytes) {
    uint32_t r;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(two_bytes)));
    return r;
}

// Blackwell sm_120a 1-instruction FP4 E2M1 pair -> FP16x2 raw bits
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val & 0xFFu), __NV_E2M1);
    uint32_t u;
    memcpy(&u, &hr, 4);
    return u;
}

// 100% bit-exact FP4 E2M1 pair * FP8 scale -> BF16x2 in 5 instructions (CVT + SHR + IADD + HFMA2.BF16 + LOP3)!
// Non-zero E2M1 in FP16 sits in [0.5..6.0] (bits 8..0 == 0), so ((u & 0x7FE07FE0) >> 3) + 0x38003800
// maps ±0 -> +2^-15 and ±m -> +m exact in BF16. One HFMA2(a, sc, -2^-15*sc) cancels 0 exact and leaves
// all m>=0.5 bit-identical (2^-15 is 32x below BF16 half-ULP), then XOR restores the exact sign bit!
__device__ __forceinline__ uint32_t e2m1x2_scaled_bf16x2(uint32_t byte_val,
                                                         __nv_bfloat162 sc2,
                                                         __nv_bfloat162 neg_eps_sc2) {
    uint32_t u = e2m1x2_to_f16x2(byte_val);
    uint32_t a_u = ((u & 0x7FE07FE0u) >> 3) + 0x38003800u;
    __nv_bfloat162 a;
    memcpy(&a, &a_u, 4);
    __nv_bfloat162 r = __hfma2(a, sc2, neg_eps_sc2);
    uint32_t r_u;
    memcpy(&r_u, &r, 4);
    return r_u ^ (u & 0x80008000u);
}

// Scale packed FP16x2 -> packed BF16x2 (exact for e2m1*e4m3 and e4m3*ue8m0!)
__device__ __forceinline__ uint32_t f16x2_scale_to_bf16x2(uint32_t h2u, float sc) {
    __half2 h2;
    memcpy(&h2, &h2u, 4);
    float2 f = __half22float2(h2);
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    uint32_t u;
    memcpy(&u, &b, 4);
    return u;
}

__device__ __forceinline__ uint32_t bf16x2_scale_to_bf16x2(uint32_t b2u, float sc) {
    __nv_bfloat162 b2;
    memcpy(&b2, &b2u, 4);
    float2 f = __bfloat1622float2(b2);
    __nv_bfloat162 out = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    uint32_t u;
    memcpy(&u, &out, 4);
    return u;
}

// Read four aligned 8x8 BF16 fragments. Each group of eight lanes
// supplies the row addresses for one matrix.
template<bool TRANSPOSE = false>
__device__ __forceinline__ uint4 ldmatrix_x4(const uint32_t *p) {
    uint4 r;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    if constexpr (TRANSPOSE) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr) : "memory");
    }
    return r;
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4],
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// Exact for NVFP4 (e2m1 * e4m3 fits losslessly in 11-bit FP16 mantissa!) with 1-cycle __hmul2 scaling!
__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 (10-bit mantissa FP32 MMA!)
__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 1-instruction FP16x2 scale (NVFP4 e2m1*e4m3 exact!) and BF16x2 scale (MXFP8 e4m3*ue8m0 exact!)
__device__ __forceinline__ uint32_t f16x2_mul_u32(uint32_t a_u, __half2 sc2) {
    __half2 a;
    memcpy(&a, &a_u, 4);
    __half2 r = __hmul2(a, sc2);
    uint32_t u;
    memcpy(&u, &r, 4);
    return u;
}

__device__ __forceinline__ uint32_t bf16x2_mul_u32(uint32_t a_u, __nv_bfloat162 sc2) {
    __nv_bfloat162 a;
    memcpy(&a, &a_u, 4);
    __nv_bfloat162 r = __hmul2(a, sc2);
    uint32_t u;
    memcpy(&u, &r, 4);
    return u;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_u32(uint32_t b_u) {
    __nv_bfloat162 b;
    memcpy(&b, &b_u, 4);
    float2 f = __bfloat1622float2(b);
    __half2 h = __float22half2_rn(f);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

template <int THREADS>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[THREADS / 32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < (THREADS / 32)) ? smem[lane] : 0.0f;
        out = warp_sum(out);
    }
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

} // namespace bl
