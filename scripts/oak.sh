#!/usr/bin/env bash
# Sync /home/austin/AI/bloodling -> Oak WSL2 ~/bloodling and run a command there.
set -euo pipefail

LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CMD="${*:-echo synced}"

# Clean tar-over-SSH sync (no nested quotes through Windows cmd)
ssh oak "wsl -d Ubuntu-24.04 -- mkdir -p /home/austi/bloodling"
tar -C "$LOCAL_ROOT" --exclude='.git' --exclude='cuda/build' --exclude='__pycache__' -cf - . \
  | ssh oak "wsl -d Ubuntu-24.04 -- tar -C /home/austi/bloodling -xf -"

ssh oak "wsl -d Ubuntu-24.04 -- bash -s" <<EOF
set -euo pipefail
export PATH="\$HOME/.blood/bin:\$HOME/.local/bin:\$PATH"
export CUDA_DIR="\$HOME/inkling-2-mini-abliterated-ingine/.cuda-toolkit/nvidia/cu13"
export LD_LIBRARY_PATH="\$HOME/bloodling/cuda/build:\$CUDA_DIR/lib:\${LD_LIBRARY_PATH:-}"
cd "\$HOME/bloodling"
$CMD
EOF
