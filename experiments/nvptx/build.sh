#!/usr/bin/env bash
# Build outside the release package. "server" never invokes nvcc or links to Bloodling's CUDA library.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
target=${BLOOD_GPU_BUILD:-"$HOME/.cache/bloodling/nvptx"}
mkdir -p "$target"
target=$(cd "$target" && pwd)
compiler="$target/toolchain/blood"
if [[ ! -x $compiler ]]; then
    echo "Build the private compiler first with bash $here/bootstrap.sh" >&2
    exit 1
fi
export BLOOD_NVPTX_CC=${BLOOD_NVPTX_CC:-clang-23}
if [[ -z ${BLOOD_PTXAS:-} ]]; then
    if [[ -n ${CUDA_DIR:-} ]]; then
        export BLOOD_PTXAS="$CUDA_DIR/bin/ptxas"
    else
        export BLOOD_PTXAS=ptxas
    fi
fi
resolve_tool() {
    command -v "$1" || { echo "Missing tool $1" >&2; return 1; }
}
BLOOD_NVPTX_CC=$(resolve_tool "$BLOOD_NVPTX_CC")
BLOOD_PTXAS=$(resolve_tool "$BLOOD_PTXAS")
"$compiler" --version
"$BLOOD_NVPTX_CC" --version
"$BLOOD_PTXAS" --version
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$target/bin"
work=$(mktemp -d "$target/build.XXXXXXXX")
echo "Generated sources, LLVM IR, PTX and assembler reports in $work"

require_reference() {
    if [[ ! -s "$root/cuda/build/libbloodling_cuda.so" ]]; then
        echo "The CUDA controls require bash cuda/build.sh from the release root" >&2
        exit 1
    fi
}

build_image() (
    local name=$1
    shift
    local src="$work/$name"
    if [[ $name == verify ]]; then
        mkdir "$src"
        cp "$here/package.blood" "$here"/{gpu,verify}/*.blood "$src/"
    else
        python3 "$here/host/prepare.py" "$root" "$src" "$@"
    fi
    cd "$src"
    if [[ $name == bloodling_bin && ! -s server.blood ]]; then
        echo "The server entry point was not staged" >&2
        exit 1
    fi
    if [[ $name == ref_* ]]; then
        "$compiler" build lab.main --release --gpu-arch=sm_120a -o "$target/bin/$name"
        return
    fi
    export BLOOD_NVPTX_DUMP_LL="$work/$name.ll" BLOOD_NVPTX_DUMP_PTX="$work/$name.ptx"
    export BLOOD_NVPTX_PTXAS_LOG="$work/$name.ptxas"
    if [[ $name == verify ]]; then
        "$compiler" build lab --emit=cubin --gpu-arch=sm_120a -o "$work/verify.cubin"
    else
        "$compiler" build lab.main --release --gpu-arch=sm_120a -o "$work/$name.bin"
        readelf -d "$work/$name.bin" > "$work/$name.dynamic"
        if grep -Eq 'NEEDED.*(libbloodling_cuda|libcudart|libnvrtc)' "$work/$name.dynamic"; then
            echo "Unexpected CUDA dependency in $name" >&2
            exit 1
        fi
    fi
    for ext in ll ptx ptxas; do
        if [[ ! -s $work/$name.$ext ]]; then
            echo "Missing compiler output $name.$ext" >&2
            exit 1
        fi
    done
    if grep -n -w 'asm' "$work/$name.ll"; then
        echo "Inline assembly found in $name LLVM IR" >&2
        exit 1
    fi
    if grep -E '[1-9][0-9]* bytes spill' "$work/$name.ptxas"; then
        echo "Warning: register spills in $name" >&2
    fi
    printf '%s device kernels: ' "$name"
    grep -c '\.entry ' "$work/$name.ptx"
    if [[ $name != verify ]]; then
        mv "$work/$name.bin" "$target/bin/$name"
    fi
)

runners() {
    require_reference
    local kind
    for kind in greedy spec prefill; do
        flags=()
        if [[ $kind != greedy ]]; then flags+=("--$kind"); fi
        build_image "ref_$kind" --cuda "${flags[@]}"
        build_image "blood_$kind" "${flags[@]}"
    done
}

microbench() {
    require_reference
    build_image verify
    local toolkit=${CUDA_DIR:-$(dirname "$(dirname "$(command -v nvcc)")")}
    local lib="$toolkit/lib64"
    if [[ ! -e $lib/libcudart.so ]]; then lib="$toolkit/lib"; fi
    local out="$target/bin/verify"
    mkdir -p "$out"
    "$toolkit/bin/nvcc" -O3 -std=c++20 -arch=sm_120a -cubin -Xptxas=-v \
        "$here/verify/tiled.cu" -o "$out/tiled.cubin"
    "${CXX:-g++}" -O3 -std=c++17 -Wall -Wextra -I"$here/verify" -I"$toolkit/include" \
        -I"$root/cuda" "$here/verify/measure.cpp" -o "$out/measure" \
        -L"$root/cuda/build" -L"$lib" -L/usr/lib/wsl/lib -L"$lib/stubs" \
        -lbloodling_cuda -lcudart -lcuda
    mv "$work/verify.cubin" "$out/blood.cubin"
}

case "${1:-server}" in
    server) build_image bloodling_bin --server ;;
    runners) runners ;;
    verify) microbench ;;
    all) build_image bloodling_bin --server; runners; microbench ;;
    *) echo "Usage: bash $0 [server|runners|verify|all]" >&2; exit 2 ;;
esac
echo "Built in $target/bin"
