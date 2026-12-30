# Bloodling — Native Blood 0.0.26 + Blackwell CUDA 13.4 Engine for Inkling 2 Mini

## Design

- **Host engine (100% native Blood `0.0.26`, zero Python, zero `std.Unsafe`):**
  - `safetensors.blood`: native safetensors binary header & JSON index parser
  - `config.blood`: Inkling 2 Mini hyperparameters & 48-visit looped execution planner (`0..5`, `6..17` × 3, `18..23`, taps at visits `5, 23, 41, 48`)
  - `weights.blood`: GPU weight loader streaming directly from `mmap` -> VRAM with on-GPU FP8 row conversion (`wproj`, `wo`, `unembed`) and NVFP4 factor calculation (`amax / denom`)
  - `engine.blood`: KV cache state manager (40 sliding rings + 8 full caches + 48×4 conv states), 48-visit forward loop (`M=1..8` speculative-verify ready from Day 1), and Blood-captured CUDA Graphs
  - `cuda_ffi.blood`: typed `extern service BlCuda` bindings over opaque `u64` device pointers
- **Compute kernels (`cuda/*.cu`, CUDA 13.4 `sm_120a`):** stateless GPU primitives (`libbloodling_cuda.so`) for dense, exact Inkling attention (sliding static-conv + full dynamic-conv + rel logits + sink + output gate), and routed MoE (NVFP4 layers 0–19, MXFP8 layers 20–23).

## Kernel Contract Registry (`cuda` backend)

Every kernel in `libbloodling_cuda.so` is verified by `tests/test_kernels.py` against independent FP64 NumPy oracles across `M ∈ {1, 3, 4, 7, 8}` via `tests/kernel_gate.py` (with automatic planted-fault rejection):

| Kernel | Input / Output Contract | Precision Contract | Hazard Shapes Covered |
| --- | --- | --- | --- |
| `bl_embed_norm` | `i64[M] -> f32[M, 2304]` (BF16-rounded) | FP64 oracle, `atol=1e-5` | `M ∈ {1, 3, 8}` |
| `bl_mix` | `0..5` blocks + residual + `Q ∈ {1..4}` AttnRes | FP64 oracle, `atol=1e-4` (f32), `2e-2` (bf16) | `M ∈ {1, 3, 8}` |
| `bl_message_gates` | Loop pass 2/3 cross-pass `tanh` controllers | FP64 oracle, `atol=3e-2` (bf16) | `M ∈ {1, 4, 8}` |
| `bl_proj` | Multi-segment BF16 & row-FP8 GEMV (`[R, 2304]`) | FP64 oracle (`2e-2` BF16; bounded FP8) | `M ∈ {1, 3, 7, 8}` |
| `bl_proj_conv` | `wo[2304, 3072]` + 4-tap `sconv` (`(c+y)/√5`) | FP64 oracle, `atol=2e-2` + state check | `M ∈ {1, 3, 7, 8}` |
| `bl_router` | `128 -> top-8` sigmoid + bias (`route_scale=8`) | Exact index match + `1e-4` weights | `M ∈ {1, 3, 7, 8}` |
| `bl_head` | `[vocab, 2304]` + `30*tanh(bf16(dot)/30)` | FP64 oracle, `atol=2e-2` | `M ∈ {1, 3, 7, 8}` |
| `bl_moe_up` | NVFP4 (E2M1+E4M3 blk16) & MXFP8 (E4M3+UE8M0 blk32), expert-coalesced M>1 | FP64 oracle (`4e-2`) + bit-exact `M=8 vs 8×M=1` | `M ∈ {1, 3, 8}` |
| `bl_moe_down` | NVFP4 & MXFP8 weighted sum + 4-tap `mlp_sconv` + spec rollback history | FP64 oracle (`5e-2`) + bit-exact `M=8 vs 8×M=1` | `M ∈ {1, 3, 8}` |
| `bl_attn_decode` | Split-K FlashDecoding (8 splits × 4 warps), `RING_CAP=1040`, full dyn-conv | FP64 oracle + bit-exact `M=8 vs 8×M=1` incl. `p=1020` wrap | `M ∈ {1, 8}` |
| `bl_df_conv_*` | DFlash2 2-tap dynamic grouped conv (`group_size=16`) prepare + finish/norm | FP64 oracle, `0` bit mismatches | `B = 8` |
| `bl_df_swa_attn` | DFlash2 4-warp non-causal block-8 SWA (`window=2048`, 32Q/8KV) | FP64 oracle (`1.5e-5` max_abs) incl. `frontier=2100` wrap | `B = 8` |
| `bl_df_topk16` | Exact 2-stage top-16 over `vocab=200058` (lower-id tie-break) | Exact match vs NumPy `lexsort` with deliberate ties | `7 × 200058` |
| `bl_df_select_path` | Rank-256 sequential Markov path selector + post-correction softcap(30.0) | Exact greedy path vs FP64 oracle | `7 × 16 × 256` |

## Stage 0 Breakthrough Roadmap (see `notes/physics_gap.json` & `notes/stack.json`)

- **RTX 5090 peak BW:** `1,792 GB/s` (text weights: `17.59 GiB`, active/tok: `~5.01 GiB` BF16 dense / `~3.36 GiB` FP8 dense)
- **Phase 1 (Complete):** Native Blood `0.0.26` engine + verified `M=1..8` Blackwell CUDA kernels + Split-K FlashDecoding + expert-coalesced MoE + CUDA Graph replay + golden parity proof (`33/33` exact greedy tokens vs PyTorch `orig_kv16_chat.json` in both BF16 and FP8)
- **Phase 2 (Complete):** Native Blood + CUDA **DFlash2 parallel block-8 diffusion drafter** (`dflash.blood`, `cuda/bl_dflash.cu`, 571 MiB FP8 / 944 MiB BF16, taps `[5, 23, 41, 48]`, 5 layers + raw LM head + top-16 + Markov candidate selector captured into a single CUDA Graph) + bit-exact speculative KV/conv rollback (`RING_CAP=1040`)
- **Phase 3 (Optional Next):** Blackwell tensor-core NVFP4 MMA (`mma.sync` / `cublasLt`) for M=8 MoE + device-side acceptance loop (zero host sync between draft & verify) + Blood-native OpenAI `/v1/chat/completions` streaming server
