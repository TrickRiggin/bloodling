# Bloodling — Native Blood 0.0.26 + Blackwell CUDA 13.4 Engine for Inkling 2 Mini

## Design

- **Host engine (100% native Blood `0.0.26`, zero Python, zero `std.Unsafe`):**
  - `safetensors.blood`: native safetensors binary header & JSON index parser
  - `tokenizer.blood`: native Blood o200k BPE tokenizer (`200,058` vocab + `424,413` packed `u64->u64` merges, `111 ms` load), exact 7-branch pre-tokenizer, streaming UTF-8 decoder, and Inkling 2 Mini chat template
  - `server.blood`: native Blood `std.sys.Net` + `std.json.Cursor` HTTP/1.1 + SSE OpenAI `/v1/chat/completions` server (`GET /health`, `GET /v1/models`, `reasoning_content` / `content` split, streaming holdback stop sequences, zero Python)
  - `config.blood`: Inkling 2 Mini hyperparameters & 48-visit looped execution planner (`0..5`, `6..17` × 3, `18..23`, taps at visits `5, 23, 41, 48`)
  - `weights.blood`: GPU weight loader streaming directly from `mmap` -> VRAM with on-GPU FP8 row conversion (`wproj`, `wo`, `unembed`) and NVFP4 factor calculation (`amax / denom`)
  - `engine.blood`: KV cache state manager (40 sliding rings + 8 full caches + 48×4 conv states), 48-visit forward loop (`M=1..8` speculative-verify ready from Day 1), and Blood-captured CUDA Graphs
  - `dflash.blood`: DFlash2 parallel block-8 diffusion drafter loader, 5-layer context KV rings, and single-graph block-8 draft + Markov selector
  - `cuda_ffi.blood`: typed `extern service BlCuda` bindings over opaque `u64` device pointers
- **Compute kernels (`cuda/*.cu`, CUDA 13.4 `-gencode arch=compute_120a,code=sm_120a`):** stateless GPU primitives (`libbloodling_cuda.so`, `0` bytes spill stores/loads across all kernels) for dense Blackwell Tensor Core MMA, vectorized single-barrier AttnRes `mix`, Split-K FlashDecoding, unified W4A16/W8A16 Blackwell `m16n8k16` routed MoE (`1,742–2,037 GB/s`), and DFlash2 MMA.

## Why W4A16 Blackwell `m16n8k16` MMA Beat W4A4 `mxf4nvf4` on RTX 5090 (`M = 1..8`)

Head-to-head cold 2-slab kill-probe on Oak's RTX 5090 (`U=34` unique experts, 101.6 MB/layer):
- Pre-MMA scalar NVFP4 MoE: `99.4 us/layer` (`1,022 GB/s` = 57.0% peak)
- W4A4 native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`: `67.8 us/layer` (`1,498 GB/s` = 83.6% peak) — slower AND requires lossy 4-bit activation quantization
- **W4A16 BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B`:** **`60.8 us/layer` (`1,671 GB/s` = 93.2% peak; `1,742–2,037 GB/s` on cold 4-slab sweep)** AND 100% lossless (`e2m1 × e4m3` has max 6 significant mantissa bits, fitting losslessly in BF16's 8-bit mantissa; `w13_factor`/`w2_factor` applied in FP32 after warp reduction -> 0-bit exact parity between `M=1` and `M=8` and `33/33` PyTorch golden match).

## Kernel Contract Registry (`cuda` backend)

Every kernel in `libbloodling_cuda.so` is verified by `tests/test_kernels.py` against independent FP64 NumPy oracles across `M ∈ {1, 3, 4, 6, 7, 8}` via `tests/kernel_gate.py` (with automatic planted-fault rejection and `ptxas -v` zero-spill audit):

| Kernel | Input / Output Contract | Precision Contract | Hazard Shapes Covered |
| --- | --- | --- | --- |
| `bl_embed_norm` | `i64[M] -> f32[M, 2304]` (BF16-rounded) | FP64 oracle, `0` bit mismatches | `M ∈ {1, 3, 8}` |
| `bl_mix` | Vectorized `float4` single-barrier `0..5` blocks + `Q ∈ {1..4}` AttnRes | FP64 oracle, `atol=1e-4` (f32), `2e-2` (bf16) | `M ∈ {1, 3, 8}` |
| `bl_message_gates` | Loop pass 2/3 cross-pass `tanh` controllers (`mg_apply` weight-reused) | FP64 oracle, `atol=3e-2` (bf16) | `M ∈ {1, 4, 8}` |
| `bl_proj` | Blackwell `m16n8k16` MMA multi-segment BF16 & row-FP8 (`[R, 2304]`) | Exact FP8 & BF16 FP64 oracles + bit-exact `M=6 vs 6×M=1` | Real 8-seg straddles (`6552/7576/8600/8632`), `M ∈ {1, 3, 6, 7, 8}` |
| `bl_proj_conv` | Blackwell `m16n8k16` MMA `wo[2304, 3072]` + 4-tap `sconv` (`(c+y)/√5`) | FP64 oracle (`2e-2`) + bit-exact `M=6 vs 6×M=1` + state check | `M ∈ {1, 3, 6, 7, 8}` |
| `bl_router` | `128 -> top-8` sigmoid + bias (`route_scale=8`) | Exact index match + `1e-4` weights | `M ∈ {1, 3, 7, 8}` |
| `bl_head` / `bl_head_raw` | Blackwell `m16n8k16` MMA `[vocab, 2304]` + optional `30*tanh(bf16(dot)/30)` | Exact FP8 & BF16 FP64 oracles + bit-exact `M=6 vs 6×M=1` | Non-16-aligned tail `V=522` (`mod 16 == 10 == 200058 % 16`) |
| `bl_spec_sample_block` | Exact GPU target-distribution speculative sampler (`M=1..8`, greedy or `T>0` top-p) | Greedy exact + `N=4000` top-p distribution `max_prob_err = 0.004` vs FP64 | Partial/full draft acceptance + top-p nucleus binary search |
| `bl_moe_up` | Unified Blackwell `m16n8k16` MMA NVFP4 & MXFP8, expert-coalesced M>1 | FP64 oracle (`4e-2`) + bit-exact `M=8 vs 8×M=1` | `M ∈ {1, 3, 8}` |
| `bl_moe_down` | Unified Blackwell `m16n8k16` MMA NVFP4 & MXFP8 + 4-tap `mlp_sconv` + rollback | FP64 oracle (`5e-2`) + bit-exact `M=8 vs 8×M=1` | `M ∈ {1, 3, 8}` |
| `bl_attn_decode` | Split-K FlashDecoding (8 splits × 4 warps), `RING_CAP=1040`, full dyn-conv | FP64 oracle + bit-exact `M=8 vs 8×M=1` incl. `p=1020` wrap | `M ∈ {1, 8}` |
| `bl_df_linear` / `bl_df_swiglu_linear` | Blackwell `m16n8k16` MMA DFlash2 projections & fused SwiGLU (`K % 128 == 0`) | Exact FP8 FP64 oracles (`1e-4` linear, `2e-2` SwiGLU) | `K ∈ {2304, 4096, 6912, 9216}`, `M = 8` |
| `bl_df_conv_*` | DFlash2 2-tap dynamic grouped conv (`group_size=16`) prepare + finish/norm | FP64 oracle, `0` bit mismatches | `B = 8` |
| `bl_df_swa_attn` | DFlash2 4-warp non-causal block-8 SWA (`window=2048`, 32Q/8KV) | FP64 oracle (`3e-5` max_abs) incl. `frontier=2100` wrap | `B = 8` |
| `bl_df_topk16` | Exact 2-stage top-16 over `vocab=200058` (lower-id tie-break) | Exact match vs NumPy `lexsort` with deliberate ties | `7 × 200058` |
| `bl_df_select_path` | Rank-256 sequential Markov path selector + post-correction softcap(30.0) | Exact greedy path vs FP64 oracle | `7 × 16 × 256` |

## Stage 0 Breakthrough Roadmap (see `notes/physics_gap.json` & `notes/stack.json`)

- **RTX 5090 peak BW:** `1,792 GB/s` (text weights: `17.59 GiB`, active/tok: `~5.01 GiB` BF16 dense / `~3.36 GiB` FP8 dense)
- **Phase 1 (Complete):** Native Blood `0.0.26` engine + verified `M=1..8` Blackwell CUDA kernels + Split-K FlashDecoding + CUDA Graph replay + `33/33` golden parity
- **Phase 2 (Complete):** Native Blood + CUDA **DFlash2 parallel block-8 diffusion drafter** (`dflash.blood`, `cuda/bl_dflash.cu`, 571 MiB FP8, taps `[5, 23, 41, 48]`, single-graph draft + Markov selector) + bit-exact rollback (`RING_CAP=1040`)
- **Phase 3 (Complete):** Unified **Blackwell `sm_120a` `m16n8k16` Tensor Core MMA** across MoE (NVFP4 + MXFP8 -> `1,742–2,037 GB/s`), Dense (`proj`, `wo`, `head` -> `1,668 GB/s`), and DFlash2 + single-barrier `float4` `mix` -> **`196.6 tok/s` plain M=1**, **`7.40 ms` M=8 verify (`1,081 tok/s` ceiling)**, **`274.7 tok/s` `greedy_512` aggregate (`1.52×` stock `llama.cpp` NVFP4 GGUF, `+38%` vs TensorFold v3.5)**, **`475.7 tok/s` GSM8K math**, `0/3,113` lossless mismatches, `33/33` exact PyTorch golden in both FP8 and BF16.
- **Phase 4 (Complete):** Native Blood `0.0.26` OpenAI `/v1/chat/completions` streaming server (`tokenizer.blood`, `server.blood`, `bl_spec_sample_block`) — `11/11` exact `AutoTokenizer` parity, `~2.9 s` full boot, **`275.4 tok/s`** live HTTP/SSE `greedy_512` (`0` HTTP overhead) and **`214.7 tok/s`** live HTTP/SSE `sampled_512` (`T=0.7, top_p=0.95`, `+19%` over TensorFold v3.5).
- **Phase 5 (Optional Next):** Block-16 / tree DFlash2 verification + multi-turn prefix KV cache reuse + structured tool-call/JSON-schema grammar constraints
