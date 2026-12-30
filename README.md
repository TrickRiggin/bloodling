# Bloodling

A clean-room, zero-Python **Blood `0.0.26` + Blackwell CUDA 13.4 (`sm_120a`)** LLM inference engine built for **Thinking Machines Inkling 2 Mini** (26.4B native NVFP4/MXFP8 looped MoE) + **DFlash2** parallel block-8 diffusion speculative decoding on an NVIDIA RTX 5090.

## Architecture

- **Blood `0.0.26` owns the entire engine host** (`2,427` LOC, zero `std.Unsafe`, zero Python at serve time):
  - `safetensors.blood` — Native Blood safetensors binary header & JSON index parser (parses all 1,244 Inkling + 81 DFlash2 tensors natively in Blood)
  - `config.blood` — Inkling 2 Mini hyperparameters & 48-visit looped execution planner (`0..5`, `6..17` × 3 passes, `18..23`, taps at `5, 23, 41, 48`, `RING_CAP=1040`)
  - `weights.blood` — Blood-driven GPU weight loader streaming directly from `mmap` -> VRAM with on-GPU FP8 row conversion (`wproj`, `wo`, `unembed`) and NVFP4 scale factor prep
  - `engine.blood` — KV cache manager (40 sliding rings + 8 full caches + 48×4 conv states with bit-exact speculative rollback), 48-visit forward loop (`M = 1..8`), and Blood-captured CUDA Graphs
  - `dflash.blood` — Native Blood DFlash2 loader, 5-layer context KV ring manager, and Blood-captured parallel block-8 diffusion drafter + Markov candidate selector
  - `cuda_ffi.blood` — Typed `extern service BlCuda` bindings over opaque `u64` device handles
- **Blackwell CUDA 13.4 (`cuda/*.cu`) owns only the stateless `sm_120a` math kernels** (`3,851` LOC -> `libbloodling_cuda.so`):
  - `bl_mem.cu` — Memory, `mmap` streaming on non-blocking stream, FP8 quant, CUDA Graph wrappers, bit-exact speculative rollback
  - `bl_dense.cu` — Embed+RMSNorm, AttnRes block mix (+ taps), 4-stage parallel cross-pass message gates, `fp8x2` streaming GEMV (`proj`, `wo+sconv`, `head`, `head_raw`), warp-parallel top-8 router
  - `bl_attn.cu` — 8-split × 4-warp Split-K FlashDecoding (`32×` KV parallelism/head, sliding static-conv + full dynamic-conv + rel logits + sink + gate)
  - `bl_moe.cu` — Hardware `cvt.rn.f16x2.e2m1x2` NVFP4 & `e4m3x2` MXFP8 routed MoE with warp-ballot expert-coalesced `M > 1` grouping (0-bit exact match between `M=8` and `8×M=1`)
  - `bl_dflash.cu` — DFlash2 2-tap dynamic grouped convs (`group_size=16`), NeoX RoPE (`theta=10000`), 4-warp non-causal block-8 SWA (`window=2048`), exact 2-stage top-16 over 200,058 vocab, and rank-256 Markov path selector (`softcap=30.0` after correction)

## Verified Benchmarks (Oak WSL2, RTX 5090 32 GB, FP8 Dense + Native NVFP4/MXFP8 MoE)

- **VRAM footprint:** `16,985 MiB` (target only) / `17,557 MiB` (target + DFlash2 FP8 drafter `571 MiB`), warm load `2.7 s`
- **Official PyTorch Golden (`orig_kv16_chat.json`):** `33/33` exact greedy tokens (`PREFILL_TOP1=200001 LOGIT=27.4948` vs `27.4948`), `0/33` speculative parity mismatches (both BF16 & FP8)
- **End-to-end 256-token lossless parity (`0/257` mismatches on every prompt):**

| Workload | Plain M=1 (CUDA Graph) | + DFlash2 Block-8 (Lossless) | Speedup | Mean Accept |
| --- | ---: | ---: | ---: | ---: |
| Golden prompt (`32` tok) | `167.0 tok/s` | **`260.9 tok/s`** | `1.56×` | `4.25 tok/step` |
| Math / GSM8K (`256` tok) | `161.1 tok/s` | **`250.8 tok/s`** | `1.56×` | `3.89 tok/step` |
| Coding / Red-Black Tree (`256` tok) | `162.3 tok/s` | **`225.1 tok/s`** | `1.39×` | `3.54 tok/step` |
| Systems Prose (`256` tok) | `162.5 tok/s` | **`211.3 tok/s`** | `1.30×` | `3.35 tok/step` |

- **Timing breakdown per speculative round:** DFlash2 block-8 draft `1.36–1.51 ms`, M=8 target verify `13.67–13.86 ms` (`12.30 ms` warm graph ceiling = `650.5 tok/s`), rollback + DFlash2 KV commit `0.18–0.21 ms`.

## Build, Test & Run (Oak WSL2 RTX 5090)

```bash
# Sync from Sequoia -> Oak WSL2, compile CUDA + Blood, and run full FP64 kernel-contract gate
./scripts/oak.sh "./cuda/build.sh && blood check && blood test --engine vm && blood build --release -o ./bloodling_bin && ~/vllm/.venv/bin/python tests/test_kernels.py"

# Verify official Inkling 2 Mini PyTorch golden (plain M=1 and DFlash2 speculative)
./scripts/oak.sh "~/vllm/.venv/bin/python tests/verify_golden.py fp8 && ~/vllm/.venv/bin/python tests/verify_golden.py fp8 --spec"

# Interactive terminal demo with DFlash2 speculative decoding
./scripts/oak.sh "~/vllm/.venv/bin/python scripts/chat_demo.py 'Explain why running an LLM in Blood + CUDA on a 5090 is wild.'"
```
