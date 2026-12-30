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
constexpr int RING_CAP = 1040; // >= WINDOW + 8 so M=8 verify never overwrites in-window keys!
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
