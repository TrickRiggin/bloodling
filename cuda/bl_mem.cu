#include "bl_api.h"
#include "bl_common.cuh"

#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace bl {
cudaStream_t g_stream = nullptr;
int32_t g_spec_record = 0;
}

namespace {

struct MmapFile {
    int fd;
    void *base;
    size_t size;
};

struct GraphHandle {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
};

__global__ void fill_i64_kernel(int64_t *dst, int64_t val, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16 *src, float *dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void bf16_to_fp8_rows_kernel(const __nv_bfloat16 *src, uint8_t *dst_fp8, float *dst_scale,
                                        int32_t rows, int32_t cols) {
    int32_t r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16 *row = src + (int64_t)r * cols;
    uint8_t *out = dst_fp8 + (int64_t)r * cols;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = fabsf(__bfloat162float(row[c]));
        if (v > local_max) local_max = v;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local_max = bl::warp_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        m = bl::warp_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float amax = smem[0];
    __syncthreads();
    float scale = amax / 448.0f;
    if (threadIdx.x == 0) dst_scale[r] = scale;

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        out[c] = (scale > 0.0f)
            ? __nv_cvt_float_to_fp8(__bfloat162float(row[c]) / scale, __NV_SATFINITE, __NV_E4M3)
            : 0;
    }
}

__global__ void compute_nvfp4_factor_kernel(const float *amax, const float *denom, int32_t denom_count,
                                            float *dst, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float d = denom[denom_count == 1 ? 0 : i];
        dst[i] = amax[i] / d;
    }
}

__global__ void spec_save_rings_kernel(const uint64_t *ring_k_tbl, const uint64_t *ring_v_tbl,
                                       const uint64_t *ring_kpos_tbl,
                                       __nv_bfloat16 *bak_k, __nv_bfloat16 *bak_v,
                                       int64_t *bak_kpos, int64_t pos) {
    int r = blockIdx.x; // 0..39
    const __nv_bfloat16 *kr = reinterpret_cast<const __nv_bfloat16 *>(static_cast<uintptr_t>(ring_k_tbl[r]));
    const __nv_bfloat16 *vr = reinterpret_cast<const __nv_bfloat16 *>(static_cast<uintptr_t>(ring_v_tbl[r]));
    const int64_t *kp = reinterpret_cast<const int64_t *>(static_cast<uintptr_t>(ring_kpos_tbl[r]));
    for (int s = 0; s < 8; ++s) {
        int64_t slot = (pos + s) % bl::RING_CAP;
        if (threadIdx.x == 0) bak_kpos[r * 8 + s] = kp[slot];
        for (int c = threadIdx.x; c < bl::KV_DIM; c += 256) {
            bak_k[(r * 8 + s) * bl::KV_DIM + c] = kr[slot * bl::KV_DIM + c];
            bak_v[(r * 8 + s) * bl::KV_DIM + c] = vr[slot * bl::KV_DIM + c];
        }
    }
}

__global__ void spec_rollback_rings_kernel(const uint64_t *ring_k_tbl, const uint64_t *ring_v_tbl,
                                           const uint64_t *ring_kpos_tbl,
                                           const __nv_bfloat16 *bak_k, const __nv_bfloat16 *bak_v,
                                           const int64_t *bak_kpos, int64_t pos, int32_t n_commit) {
    int r = blockIdx.x; // 0..39
    __nv_bfloat16 *kr = reinterpret_cast<__nv_bfloat16 *>(static_cast<uintptr_t>(ring_k_tbl[r]));
    __nv_bfloat16 *vr = reinterpret_cast<__nv_bfloat16 *>(static_cast<uintptr_t>(ring_v_tbl[r]));
    int64_t *kp = reinterpret_cast<int64_t *>(static_cast<uintptr_t>(ring_kpos_tbl[r]));
    for (int s = n_commit; s < 8; ++s) {
        int64_t slot = (pos + s) % bl::RING_CAP;
        if (threadIdx.x == 0) kp[slot] = bak_kpos[r * 8 + s];
        for (int c = threadIdx.x; c < bl::KV_DIM; c += 256) {
            kr[slot * bl::KV_DIM + c] = bak_k[(r * 8 + s) * bl::KV_DIM + c];
            vr[slot * bl::KV_DIM + c] = bak_v[(r * 8 + s) * bl::KV_DIM + c];
        }
    }
}

__global__ void spec_rollback_convs_kernel(const uint64_t *conv_k_tbl, const uint64_t *conv_v_tbl,
                                           const uint64_t *conv_attn_tbl, const uint64_t *conv_mlp_tbl,
                                           int32_t n_commit) {
    int v = blockIdx.x; // 0..47
    float *ck = reinterpret_cast<float *>(static_cast<uintptr_t>(conv_k_tbl[v]));
    float *cv = reinterpret_cast<float *>(static_cast<uintptr_t>(conv_v_tbl[v]));
    float *ca = reinterpret_cast<float *>(static_cast<uintptr_t>(conv_attn_tbl[v]));
    float *cm = reinterpret_cast<float *>(static_cast<uintptr_t>(conv_mlp_tbl[v]));
    for (int j = 0; j < 3; ++j) {
        int src = 3 + n_commit + j;
        for (int c = threadIdx.x; c < bl::KV_DIM; c += 256) {
            ck[j * bl::KV_DIM + c] = ck[src * bl::KV_DIM + c];
            cv[j * bl::KV_DIM + c] = cv[src * bl::KV_DIM + c];
        }
        for (int c = threadIdx.x; c < bl::H; c += 256) {
            ca[j * bl::H + c] = ca[src * bl::H + c];
            cm[j * bl::H + c] = cm[src * bl::H + c];
        }
    }
}

} // namespace

extern "C" {

int32_t bl_init(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    if (bl::g_stream == nullptr) {
        if (cudaStreamCreateWithFlags(&bl::g_stream, cudaStreamNonBlocking) != cudaSuccess) return -2;
    }
    return 0;
}

int32_t bl_gpu_info(int32_t *major, int32_t *minor, uint64_t *free_bytes, uint64_t *total_bytes) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -1;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -2;
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    if (free_bytes) *free_bytes = (uint64_t)f;
    if (total_bytes) *total_bytes = (uint64_t)t;
    return 0;
}

int32_t bl_sync(void) {
    cudaError_t err = bl::g_stream ? cudaStreamSynchronize(bl::g_stream) : cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[bloodling cuda] sync error: %s\n", cudaGetErrorString(err));
        return (int32_t)err;
    }
    return 0;
}

uint64_t bl_timer_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t bl_alloc(uint64_t bytes) {
    if (bytes == 0) bytes = 16;
    void *p = nullptr;
    cudaError_t err = cudaMalloc(&p, (size_t)bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[bloodling cuda] cudaMalloc(%llu) failed: %s\n",
                (unsigned long long)bytes, cudaGetErrorString(err));
        return 0;
    }
    return bl::to_u64(p);
}

int32_t bl_free(uint64_t dptr) {
    if (dptr == 0) return 0;
    return cudaFree(bl::as_ptr(dptr)) == cudaSuccess ? 0 : -1;
}

int32_t bl_zero(uint64_t dptr, uint64_t bytes) {
    if (dptr == 0 || bytes == 0) return 0;
    return cudaMemsetAsync(bl::as_ptr(dptr), 0, (size_t)bytes, bl::g_stream) == cudaSuccess ? 0 : -1;
}

int32_t bl_fill_i64(uint64_t dptr, int64_t val, int64_t count) {
    if (dptr == 0 || count <= 0) return 0;
    int threads = 256;
    int blocks = (int)((count + threads - 1) / threads);
    fill_i64_kernel<<<blocks, threads, 0, bl::g_stream>>>(bl::as_t<int64_t>(dptr), val, count);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t bl_copy_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(bl::as_ptr(dst), bl::as_ptr(src), (size_t)bytes,
                           cudaMemcpyDeviceToDevice, bl::g_stream) == cudaSuccess ? 0 : -1;
}

int32_t bl_upload_u8(uint64_t dptr, const uint8_t *src, uint64_t bytes) {
    if (bytes == 0) return 0;
    // Sync stream before returning so Blood can safely drop the host Vec immediately after FFI call.
    if (cudaMemcpyAsync(bl::as_ptr(dptr), src, (size_t)bytes,
                        cudaMemcpyHostToDevice, bl::g_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(bl::g_stream) == cudaSuccess ? 0 : -2;
}

int32_t bl_upload_i32(uint64_t dptr, const int32_t *src, int64_t count) {
    return bl_upload_u8(dptr, reinterpret_cast<const uint8_t *>(src), (uint64_t)count * sizeof(int32_t));
}

int32_t bl_upload_i64(uint64_t dptr, const int64_t *src, int64_t count) {
    return bl_upload_u8(dptr, reinterpret_cast<const uint8_t *>(src), (uint64_t)count * sizeof(int64_t));
}

int32_t bl_upload_f32(uint64_t dptr, const float *src, int64_t count) {
    return bl_upload_u8(dptr, reinterpret_cast<const uint8_t *>(src), (uint64_t)count * sizeof(float));
}

int32_t bl_upload_u64(uint64_t dptr, const uint64_t *src, int64_t count) {
    return bl_upload_u8(dptr, reinterpret_cast<const uint8_t *>(src), (uint64_t)count * sizeof(uint64_t));
}

int32_t bl_download_f32(float *dst, uint64_t dptr, int64_t count) {
    if (count <= 0) return 0;
    if (bl_sync() != 0) return -1;
    return cudaMemcpy(dst, bl::as_ptr(dptr), (size_t)count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
}

int32_t bl_download_i32(int32_t *dst, uint64_t dptr, int64_t count) {
    if (count <= 0) return 0;
    if (bl_sync() != 0) return -1;
    return cudaMemcpy(dst, bl::as_ptr(dptr), (size_t)count * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
}

int32_t bl_download_i64(int64_t *dst, uint64_t dptr, int64_t count) {
    if (count <= 0) return 0;
    if (bl_sync() != 0) return -1;
    return cudaMemcpy(dst, bl::as_ptr(dptr), (size_t)count * sizeof(int64_t), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
}

int32_t bl_download_u16(uint16_t *dst, uint64_t dptr, int64_t count) {
    if (count <= 0) return 0;
    if (bl_sync() != 0) return -1;
    return cudaMemcpy(dst, bl::as_ptr(dptr), (size_t)count * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
}

uint64_t bl_mmap_open(const char *path, uint64_t *out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    void *base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return 0;
    }
    madvise(base, (size_t)st.st_size, MADV_SEQUENTIAL);
    auto *mf = new MmapFile{fd, base, (size_t)st.st_size};
    if (out_size) *out_size = (uint64_t)st.st_size;
    return bl::to_u64(mf);
}

int32_t bl_mmap_close(uint64_t handle) {
    if (handle == 0) return 0;
    auto *mf = bl::as_t<MmapFile>(handle);
    munmap(mf->base, mf->size);
    close(mf->fd);
    delete mf;
    return 0;
}

int32_t bl_mmap_read_bytes(uint64_t handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    if (handle == 0) return -1;
    auto *mf = bl::as_t<MmapFile>(handle);
    if (offset + len > mf->size) return -2;
    memcpy(dst, static_cast<const uint8_t *>(mf->base) + offset, (size_t)len);
    return 0;
}

int32_t bl_mmap_upload_raw(uint64_t handle, uint64_t file_offset, uint64_t dst_dptr, uint64_t bytes) {
    if (handle == 0 || dst_dptr == 0) return -1;
    auto *mf = bl::as_t<MmapFile>(handle);
    if (file_offset + bytes > mf->size) return -2;
    const uint8_t *src = static_cast<const uint8_t *>(mf->base) + file_offset;
    // Upload strictly on bl::g_stream (never mix default stream 0 with cudaStreamNonBlocking!)
    constexpr size_t CHUNK = 64ull * 1024ull * 1024ull;
    uint8_t *dst = bl::as_t<uint8_t>(dst_dptr);
    size_t done = 0;
    while (done < bytes) {
        size_t n = (bytes - done < CHUNK) ? (size_t)(bytes - done) : CHUNK;
        if (cudaMemcpyAsync(dst + done, src + done, n, cudaMemcpyHostToDevice, bl::g_stream) != cudaSuccess) return -3;
        done += n;
    }
    return cudaStreamSynchronize(bl::g_stream) == cudaSuccess ? 0 : -4;
}

int32_t bl_mmap_upload_bf16_as_f32(uint64_t handle, uint64_t file_offset, uint64_t dst_f32_dptr, int64_t numel) {
    if (handle == 0 || dst_f32_dptr == 0 || numel <= 0) return -1;
    uint64_t bytes = (uint64_t)numel * 2;
    uint64_t tmp = bl_alloc(bytes);
    if (tmp == 0) return -2;
    int32_t rc = bl_mmap_upload_raw(handle, file_offset, tmp, bytes);
    if (rc == 0) {
        int threads = 256;
        int blocks = (int)((numel + threads - 1) / threads);
        bf16_to_f32_kernel<<<blocks, threads, 0, bl::g_stream>>>(
            bl::as_t<const __nv_bfloat16>(tmp), bl::as_t<float>(dst_f32_dptr), numel);
        rc = bl_sync();
    }
    bl_free(tmp);
    return rc;
}

int32_t bl_bf16_to_fp8_rows(uint64_t src_bf16, uint64_t dst_fp8, uint64_t dst_scale_f32,
                            int32_t rows, int32_t cols) {
    if (rows <= 0 || cols <= 0) return -1;
    bf16_to_fp8_rows_kernel<<<rows, 256, 0, bl::g_stream>>>(
        bl::as_t<const __nv_bfloat16>(src_bf16),
        bl::as_t<uint8_t>(dst_fp8),
        bl::as_t<float>(dst_scale_f32),
        rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_compute_nvfp4_factor(uint64_t amax_f32, uint64_t denom_f32, int32_t denom_count,
                                uint64_t dst_factor_f32, int32_t num_experts) {
    int threads = 128;
    int blocks = (num_experts + threads - 1) / threads;
    compute_nvfp4_factor_kernel<<<blocks, threads, 0, bl::g_stream>>>(
        bl::as_t<const float>(amax_f32),
        bl::as_t<const float>(denom_f32),
        denom_count,
        bl::as_t<float>(dst_factor_f32),
        num_experts);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t bl_graph_begin(void) {
    return cudaStreamBeginCapture(bl::g_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess ? 0 : -1;
}

uint64_t bl_graph_end(void) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(bl::g_stream, &graph) != cudaSuccess || graph == nullptr) return 0;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return 0;
    }
    return bl::to_u64(new GraphHandle{graph, exec});
}

int32_t bl_graph_launch(uint64_t graph_exec) {
    if (graph_exec == 0) return -1;
    auto *gh = bl::as_t<GraphHandle>(graph_exec);
    return cudaGraphLaunch(gh->exec, bl::g_stream) == cudaSuccess ? 0 : -2;
}

int32_t bl_graph_destroy(uint64_t graph_exec) {
    if (graph_exec == 0) return 0;
    auto *gh = bl::as_t<GraphHandle>(graph_exec);
    cudaGraphExecDestroy(gh->exec);
    cudaGraphDestroy(gh->graph);
    delete gh;
    return 0;
}

float bl_debug_sum_f32(uint64_t dptr, int64_t count) {
    if (dptr == 0 || count <= 0) return 0.0f;
    bl_sync();
    float *h = new float[count];
    cudaMemcpy(h, bl::as_ptr(dptr), (size_t)count * sizeof(float), cudaMemcpyDeviceToHost);
    double s = 0.0;
    for (int64_t i = 0; i < count; ++i) s += (double)h[i] * (double)h[i];
    delete[] h;
    return (float)sqrt(s);
}

float bl_debug_sum_bf16(uint64_t dptr, int64_t count) {
    if (dptr == 0 || count <= 0) return 0.0f;
    bl_sync();
    uint16_t *h = new uint16_t[count];
    cudaMemcpy(h, bl::as_ptr(dptr), (size_t)count * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    double s = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        uint32_t u = ((uint32_t)h[i]) << 16;
        float v;
        memcpy(&v, &u, 4);
        s += (double)v * (double)v;
    }
    delete[] h;
    return (float)sqrt(s);
}

int32_t bl_set_spec_record(int32_t enable) {
    bl::g_spec_record = enable ? 1 : 0;
    return 0;
}

int32_t bl_spec_save_rings(uint64_t ring_k_tbl, uint64_t ring_v_tbl, uint64_t ring_kpos_tbl,
                           uint64_t bak_k, uint64_t bak_v, uint64_t bak_kpos, int64_t pos) {
    spec_save_rings_kernel<<<40, 256, 0, bl::g_stream>>>(
        bl::as_t<const uint64_t>(ring_k_tbl),
        bl::as_t<const uint64_t>(ring_v_tbl),
        bl::as_t<const uint64_t>(ring_kpos_tbl),
        bl::as_t<__nv_bfloat16>(bak_k),
        bl::as_t<__nv_bfloat16>(bak_v),
        bl::as_t<int64_t>(bak_kpos),
        pos);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t bl_spec_rollback(uint64_t ring_k_tbl, uint64_t ring_v_tbl, uint64_t ring_kpos_tbl,
                         uint64_t bak_k, uint64_t bak_v, uint64_t bak_kpos,
                         uint64_t conv_k_tbl, uint64_t conv_v_tbl,
                         uint64_t conv_attn_tbl, uint64_t conv_mlp_tbl,
                         int64_t pos, int32_t n_commit) {
    if (n_commit <= 0 || n_commit >= 8) return 0;
    spec_rollback_rings_kernel<<<40, 256, 0, bl::g_stream>>>(
        bl::as_t<const uint64_t>(ring_k_tbl),
        bl::as_t<const uint64_t>(ring_v_tbl),
        bl::as_t<const uint64_t>(ring_kpos_tbl),
        bl::as_t<const __nv_bfloat16>(bak_k),
        bl::as_t<const __nv_bfloat16>(bak_v),
        bl::as_t<const int64_t>(bak_kpos),
        pos, n_commit);
    if (cudaGetLastError() != cudaSuccess) return -1;
    spec_rollback_convs_kernel<<<48, 256, 0, bl::g_stream>>>(
        bl::as_t<const uint64_t>(conv_k_tbl),
        bl::as_t<const uint64_t>(conv_v_tbl),
        bl::as_t<const uint64_t>(conv_attn_tbl),
        bl::as_t<const uint64_t>(conv_mlp_tbl),
        n_commit);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
