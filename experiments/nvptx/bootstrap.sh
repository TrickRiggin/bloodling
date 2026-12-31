#!/usr/bin/env bash
# Build a private compiler. The installed blood and its standard library stay intact.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
target=${BLOOD_GPU_BUILD:-"$HOME/.cache/bloodling/nvptx"}
mkdir -p "$target"
target=$(cd "$target" && pwd)
seed=$(command -v "${BLOOD_SEED:-blood}")
revision=324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f
sha=7ca3d0b745c1a051de6957367542563651d4760ab7d19a6bc85ec94c73e2e53f
archive=${BLOOD_GPU_SOURCE:-"$target/$revision.tar.gz"}

"$seed" --version
if [[ ! -f "$archive" ]]; then
    if [[ -n "${BLOOD_GPU_SOURCE:-}" ]]; then
        echo "Missing BLOOD_GPU_SOURCE archive at $archive" >&2
        exit 1
    fi
    curl --fail --location --retry 3 "https://codeload.github.com/anomalyco/blood/tar.gz/$revision" -o "$archive.part"
    printf '%s  %s\n' "$sha" "$archive.part" | sha256sum -c -
    mv "$archive.part" "$archive"
fi
printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -

# Keep source and logs so the exact compiler can be inspected. Never mix
# a previous build's standard library with a freshly patched executable.
work=$(mktemp -d "$target/compiler.XXXXXXXX")
echo "Compiler workspace $work"
mkdir "$work/source" "$work/bin"
tar xzf "$archive" --strip-components=1 -C "$work/source"
cd "$work/source"
sh tools/stage-bootstrap-ws.sh "$work/ws"
cd "$work/ws"
patch -p1 --batch --fuzz=0 < "$here/compiler/nvvm.patch"
export BLOOD_OBJ_CACHE=0
SOURCE_DATE_EPOCH=0 "$seed" build --db "$work/db" blood.drive.main -o "$work/bin/blood" 2>&1 | tee "$work/bootstrap.log"
"$work/bin/blood" build --std-store "$work/bin/std-store" 2>&1 | tee "$work/stdlib.log"
"$work/bin/blood" --version
ln -sfnT "$work/bin" "$target/toolchain"
echo "Compiler ready in $target/toolchain"
