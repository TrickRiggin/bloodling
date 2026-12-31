#!/usr/bin/env bash
# The CUDA library is a reference and measurement harness here only.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
target=${BLOOD_GPU_BUILD:-"$HOME/.cache/bloodling/nvptx"}
target=$(cd "$target" && pwd)
dir="$target/bin/verify"
out=${1:?Usage: bash check-kernels.sh NEW_OUTPUT_DIR [ROUNDS] [GROUP ...]}
rounds=${2:-0}
if [[ ! $rounds =~ ^[0-9]+$ ]]; then echo "ROUNDS must be a nonnegative integer" >&2; exit 2; fi
mkdir "$out"
out=$(cd "$out" && pwd)
groups=(argmax router window head moe dense norm mix attn draft pick pgate pdense pmoe pattn sample)
if (( $# > 2 )); then groups=("${@:3}"); fi
lib=${CUDA_DIR:-/usr/local/cuda}
export LD_LIBRARY_PATH="$root/cuda/build:$lib/lib64:$lib/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD
cd "$out"
ln -s "$dir/tiled.cubin" tiled.cubin
for op in "${groups[@]}"; do
    echo "Checking $op"
    SAVE=1 "$dir/measure" "$dir/blood.cubin" "$op" "$rounds" >"$op.csv" 2> >(tee "$op.log" >&2)
    # The C++ check compares every byte before writing. Check again on
    # disk. Heterogeneous FP32, BF16, integer and cache buffers are bytes.
    test -s ref.bin
    cmp ref.bin candidate.bin
    bytes=$(stat -c '%s' ref.bin)
    printf '%s %s ' "$op" "$bytes" >> checksums.txt
    sha256sum ref.bin | cut -d' ' -f1 >> checksums.txt
    # A bounded packed-word sample is used ONLY for the independent
    # planted-fault check. Tensor decoding in Python is memory-intensive.
    n=$((bytes < 524288 ? bytes / 4 * 4 : 524288))
    head -c "$n" ref.bin > "$op.ref"
    head -c "$n" candidate.bin > "$op.cand"
    python3 "$root/tests/kernel_gate.py" compare --bit-exact --dtype i32 \
        --ref-bin "$op.ref" --cand-bin "$op.cand" --json "$op.control.json"
    rm ref.bin candidate.bin
done
echo "Kernel checks complete in $out"
