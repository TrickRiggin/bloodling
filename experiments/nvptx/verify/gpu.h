#pragma once
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include "bl_api.h"

// Both implementations run on the current Bloodling stream, including
// during graph capture. No buffer copies or stream sync in dispatch.
namespace bl {
extern cudaStream_t g_stream;
}

inline void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        abort();
    }
}
inline void check(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(e, &msg);
        fprintf(stderr, "CUDA driver error %d: %s\n", int(e), msg ? msg : "unknown");
        abort();
    }
}
inline void check(int status) {
    if (status != 0) {
        fprintf(stderr, "Bloodling error %d\n", status);
        abort();
    }
}

struct Image {
    CUmodule mod{};
    void load(const char *file) {
        if (!file || !*file) {
            fprintf(stderr, "Missing cubin path\n");
            abort();
        }
        check(cuModuleLoad(&mod, file));
    }
    CUfunction kernel(const char *name) const {
        CUfunction f{};
        check(cuModuleGetFunction(&f, mod, name));
        check(cuFuncLoad(f)); // finish lazy loading before any graph capture
        return f;
    }
};
template <class... Args>
inline void grid(CUfunction f, int blocks, int rows, int threads, int shared, Args... args) {
    void *params[] = {&args...};
    check(cuLaunchKernel(f, blocks, rows, 1, threads, 1, 1, shared, bl::g_stream, params, nullptr));
}
template <class... Args> inline void launch(CUfunction f, int blocks, int threads, int shared, Args... args) {
    grid(f, blocks, 1, threads, shared, args...);
}
