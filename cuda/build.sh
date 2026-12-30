#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_DIR="${CUDA_DIR:-$HOME/inkling-2-mini-abliterated-ingine/.cuda-toolkit/nvidia/cu13}"
NVCC="$CUDA_DIR/bin/nvcc"

if [ ! -x "$NVCC" ]; then
  echo "error: nvcc not found at $NVCC (set CUDA_DIR)" >&2
  exit 1
fi

mkdir -p "$ROOT/cuda/build"
echo "[bloodling] compiling CUDA 13.4 sm_120a (accelerated) kernels -> cuda/build/libbloodling_cuda.so"
"$NVCC" -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a --shared -Xcompiler -fPIC \
  -I"$ROOT/cuda" -I"$CUDA_DIR/include" \
  -L"$CUDA_DIR/lib" -Xlinker "-rpath,$CUDA_DIR/lib" \
  "$ROOT/cuda/bl_mem.cu" \
  "$ROOT/cuda/bl_dense.cu" \
  "$ROOT/cuda/bl_attn.cu" \
  "$ROOT/cuda/bl_moe.cu" \
  "$ROOT/cuda/bl_dflash.cu" \
  -o "$ROOT/cuda/build/libbloodling_cuda.so" -lcudart
ls -lh "$ROOT/cuda/build/libbloodling_cuda.so"
