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
cudaGraphConditionalHandle g_draft_width = 0;
int64_t *g_width_out = nullptr;
const int64_t *g_prefill_cursor = nullptr;
}

namespace {

struct MmapFile {
    int fd;
    void *base;
    size_t size;
};

struct AdaptiveCapture {
    cudaGraph_t root = nullptr;
    cudaGraph_t *bodies = nullptr; // owned by the switch node
    int branches = 0;
    bool active = false;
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

// A verification block cannot overwrite a live sliding key. Any rejected
// positions ahead of the committed frontier are causally masked and will
// be overwritten before use. Only the three live FIR taps need restoring.
static_assert(bl::RING_CAP >= bl::WINDOW + 8);
__global__ void rollback_convs_kernel(const uint64_t *ck, const uint64_t *cv,
                                      const uint64_t *ca, const uint64_t *cm, int keep) {
    int v = blockIdx.x, kind = blockIdx.y / 3, row = blockIdx.y % 3;
    int width = (kind < 2 ? bl::KV_DIM : bl::H) / 4;
    const uint64_t *table = kind == 0 ? ck : kind == 1 ? cv : kind == 2 ? ca : cm;
    auto state = reinterpret_cast<float4 *>(table[v]);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        state[row * width + i] = state[(3 + keep + row) * width + i];
}

__global__ void seed_step_kernel(int64_t *tokens, int64_t *position, int64_t anchor, int64_t pos) {
    tokens[0] = anchor;
    position[0] = pos;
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
    if (cudaMemcpyAsync(dst, bl::as_ptr(dptr), (size_t)count * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, bl::g_stream) != cudaSuccess) return -2;
    return bl_sync();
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

int32_t bl_prefill_graph_begin(uint64_t cursor) {
    if (!cursor || bl_graph_begin() != 0) return -1;
    bl::g_prefill_cursor = bl::as_t<const int64_t>(cursor);
    return 0;
}

uint64_t bl_graph_end(void) {
    bl::g_prefill_cursor = nullptr;
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(bl::g_stream, &graph) != cudaSuccess || graph == nullptr) return 0;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return 0;
    }
    return bl::to_u64(new GraphHandle{graph, exec});
}

// The GPU selector writes one conditional handle per round.
// Record only the verification paths in SWITCH bodies. All branches
// reuse the same buffers because at most one body is ever executed.
uint64_t bl_adaptive_begin(uint64_t width_i64) {
    if (!width_i64) return 0;
    bl::g_width_out = bl::as_t<int64_t>(width_i64);
    auto *cap = new AdaptiveCapture;
    if (cudaGraphCreate(&cap->root, 0) != cudaSuccess ||
        cudaGraphConditionalHandleCreate(&bl::g_draft_width, cap->root, 7, cudaGraphCondAssignDefault) != cudaSuccess ||
        cudaStreamBeginCaptureToGraph(bl::g_stream, cap->root, nullptr, nullptr, 0,
                                      cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        bl_adaptive_end(bl::to_u64(cap), 0);
        return 0;
    }
    cap->active = true;
    return bl::to_u64(cap);
}

int32_t bl_adaptive_branch(uint64_t capture, int32_t width) {
    auto *cap = bl::as_t<AdaptiveCapture>(capture);
    if (!cap || !cap->active || width != cap->branches + 1 || width > 8) return -1;
    cudaGraphNode_t last = nullptr;
    if (width == 1) {
        cudaStreamCaptureStatus state;
        const cudaGraphNode_t *deps = nullptr;
        size_t count = 0;
        if (cudaStreamGetCaptureInfo(bl::g_stream, &state, nullptr, nullptr, &deps, nullptr, &count) != cudaSuccess ||
            state != cudaStreamCaptureStatusActive || count != 1) return -2;
        last = deps[0];
    }
    cudaGraph_t graph;
    cap->active = false;
    if (cudaStreamEndCapture(bl::g_stream, &graph) != cudaSuccess) return -3;
    if (width == 1) {
        cudaGraphNode_t node;
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = bl::g_draft_width;
        params.conditional.type = cudaGraphCondTypeSwitch;
        params.conditional.size = 8;
        bl::g_draft_width = 0;
        bl::g_width_out = nullptr;
        if (cudaGraphAddNode(&node, cap->root, &last, nullptr, 1, &params) != cudaSuccess) return -4;
        cap->bodies = params.conditional.phGraph_out;
    }
    if (cudaStreamBeginCaptureToGraph(bl::g_stream, cap->bodies[width - 1], nullptr, nullptr, 0,
                                      cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -5;
    cap->active = true;
    ++cap->branches;
    return 0;
}

uint64_t bl_adaptive_end(uint64_t capture, int32_t success) {
    auto *cap = bl::as_t<AdaptiveCapture>(capture);
    if (!cap) return 0;
    bl::g_draft_width = 0;
    bl::g_width_out = nullptr;
    cudaGraph_t graph;
    if (cap->active && cudaStreamEndCapture(bl::g_stream, &graph) != cudaSuccess) success = 0;
    cudaGraphExec_t exec = nullptr;
    if (success && cap->branches == 8 &&
        cudaGraphInstantiate(&exec, cap->root, nullptr, nullptr, 0) == cudaSuccess) {
        auto result = bl::to_u64(new GraphHandle{cap->root, exec});
        delete cap;
        return result;
    }
    if (cap->root) cudaGraphDestroy(cap->root);
    delete cap;
    return 0;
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

int32_t bl_rollback_convs(uint64_t ck, uint64_t cv, uint64_t ca, uint64_t cm, int32_t keep) {
    if (keep < 0 || keep > 8) return -1;
    if (keep == 8) return 0;
    rollback_convs_kernel<<<dim3(48, 12), 256, 0, bl::g_stream>>>(
        bl::as_t<const uint64_t>(ck), bl::as_t<const uint64_t>(cv),
        bl::as_t<const uint64_t>(ca), bl::as_t<const uint64_t>(cm), keep);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int32_t bl_seed_step(uint64_t tokens, uint64_t position, int64_t anchor, int64_t pos) {
    seed_step_kernel<<<1, 1, 0, bl::g_stream>>>(bl::as_t<int64_t>(tokens),
        bl::as_t<int64_t>(position), anchor, pos);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
