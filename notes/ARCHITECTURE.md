# Bloodling — Native Blood 0.0.26 + Blackwell CUDA 13.4 Engine for Inkling 2 Mini

## Design

- **Host engine (100% native Blood `0.0.26`, `4,512` LOC, zero Python, zero `std.Unsafe`):**
  - `safetensors.blood`: native safetensors binary header & JSON index parser
  - `tokenizer.blood`: native Blood o200k BPE tokenizer (`200,058` vocab + `424,413` packed `u64->u64` merges, `~111–202 ms` load), exact 7-branch pre-tokenizer, streaming UTF-8 decoder, and Inkling 2 Mini chat template
  - `server.blood`: native Blood `std.sys.Net` + `std.json.Cursor` HTTP/1.1 + SSE OpenAI `/v1/chat/completions` server (`GET /health`, `GET /v1/models`, `65,536` default context window, `reasoning_content` / `content` split, streaming holdback stop sequences, zero Python)
  - `config.blood`: Inkling 2 Mini hyperparameters & 48-visit looped execution planner (`0..5`, `6..17` × 3, `18..23`, taps at visits `5, 23, 41, 48`, `PREFILL_CHUNK=1024`, `PREFILL_HALF=512`, `RING_CAP=2048`)
  - `weights.blood`: GPU weight loader streaming directly from `mmap` -> VRAM with on-GPU FP8 row conversion (`wproj`, `wo`, `unembed`) and NVFP4 factor calculation (`amax / denom`)
  - `engine.blood`: KV cache state manager (40 sliding rings + 8 full caches + 48×4 conv states), chunked prefill + 48-visit forward loop (`M=1..1024`), and **5 Blood-captured CUDA Graphs** (`M1`, `M8_VERIFY`, `DFLASH2`, `PF1024`, `PF512`)
  - `dflash.blood`: DFlash2 parallel block-8 diffusion drafter loader, 5-layer context KV rings (tail-only `<= 2048` commit during long prefill), and single-graph block-8 draft + Markov selector
  - `cuda_ffi.blood`: typed `extern service BlCuda` bindings over opaque `u64` device pointers
- **Compute kernels (`cuda/*.cu`, CUDA 13.4 `-gencode arch=compute_120a,code=sm_120a`):** stateless GPU primitives (`libbloodling_cuda.so`, **76 kernels, `0` bytes spill stores/loads across every `.cu` file**) for dense Blackwell Tensor Core MMA, vectorized single-barrier AttnRes `mix`, Split-K FlashDecoding + full-MMA FlashAttention-2 prefill, unified W4A16/W8A16 Blackwell `m16n8k16` routed MoE (decode + `64×64` tiled `4 CTAs/SM` prefill with 5-instruction bit-exact `HFMA2.BF16` NVFP4 dequant), parallel 4-tap causal FIR convs, and DFlash2 MMA.

## Key Blackwell `sm_120a` Kernel Architecture Wins

### 1. Why W4A16 Blackwell `m16n8k16` MMA Beat W4A4 `mxf4nvf4` on Decode (`M = 1..8`)
Head-to-head cold 2-slab kill-probe on Oak's RTX 5090 (`U=34` unique experts, 101.6 MB/layer):
- Pre-MMA scalar NVFP4 MoE: `99.4 us/layer` (`1,022 GB/s` = 57.0% peak)
- W4A4 native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`: `67.8 us/layer` (`1,498 GB/s` = 83.6% peak) — slower AND requires lossy 4-bit activation quantization
- **W4A16 BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B`:** **`60.8 us/layer` (`1,671 GB/s` = 93.2% peak; `1,742–2,037 GB/s` on cold 4-slab sweep)** AND 100% lossless (`e2m1 × e4m3` has max 5 significant mantissa bits, fitting losslessly in BF16's 7-bit mantissa; `w13_factor`/`w2_factor` applied in FP32 after warp reduction -> 0-bit exact parity between `M=1` and `M=8`).

### 2. Why Phase 5 Prefill Hit `9,614 tok/s` (`+23%` to `+43.6%` Faster Than Stock `llama.cpp` `b13810`)
- **5-Instruction Bit-Exact `HFMA2.BF16` NVFP4 Dequant (`bl::e2m1x2_scaled_bf16x2`):** Hardware `cvt.rn.f16x2.e2m1x2` maps non-zero E2M1 into `[0.5..6.0]` with bits `8..0 == 0`. Right-shifting by 3 and adding `0x38003800` maps `±0 -> +2^-15` and `±m -> +m` exact in BF16; one `__hfma2(a, sc2, -2^-15 * sc2)` cancels zero bit-exact while leaving every `m >= 0.5` bit-identical (`2^-15` is `32×` below BF16 half-ULP), then XOR restores the exact sign bit. Verified exhaustively: **`0` mismatches across all `4,064` finite `(e2m1, e4m3)` pairs**, **zero `__shfl_sync`**, **zero activation conversion**, **`63` regs / `18.9 KB` smem (`4 CTAs/SM`, `0` spills)**, **`L2::evict_first`** streaming loads!
- **Full-MMA Blackwell FlashAttention-2 (`attn_prefill_mma_kernel`):** `BQ=64 × BK=32`, 128 threads, `0` spills, Tensor Core `m16n8k16` for **both `QK^T` and `PV`** (matching C->A fragment layout with zero shuffles), register-only 4-lane warp-shuffle online softmax, and near-diagonal `sRel[16][96]` staged ONLY when `min_d < 1024` (long-range full-attention tiles skip relative-position math entirely -> `3.9×` speedup at `pos=32K`!).
- **All 3 4-Tap Causal FIR Convs Parallelized Across `M`:** `kv_conv_and_store_prefill_kernel`, `sconv_parallel_kernel`, and `moe_sconv_parallel_kernel` run across `4,096–9,216` CTAs with `0` bit mismatches vs serial decode.
- **Dual Chunked Prefill CUDA Graphs (`PF1024` + `PF512`):** Captured on shared `b_pf` buffers (skipping the `[1024, 200058]` logits tensor -> saves `820 MB` VRAM!), eliminating ~960 eager WSL2 launches per chunk, with lazy scratch pre-allocated once at `MAX_PREFILL_M=1024` so graph pointers never relocate.

## Kernel Contract Registry (`cuda` backend)

Every kernel in `libbloodling_cuda.so` (**76 kernels, `0` bytes spill stores/loads**) is verified by `tests/test_kernels.py` against independent FP64 NumPy oracles across decode (`M ∈ {1..8}`) AND prefill (`M ∈ {30, 75, 128, 256}`, wraparound `pos=1900`, `tau` boundary `pos=8192`) via `tests/kernel_gate.py` with automatic planted-fault rejection:

| Kernel | Input / Output Contract | Precision Contract | Hazard Shapes Covered |
| --- | --- | --- | --- |
| `bl_embed_norm` | `i64[M] -> f32[M, 2304]` (BF16-rounded) | FP64 oracle, `0` bit mismatches | `M ∈ {1, 3, 8}` |
| `bl_mix` | Vectorized `float4` single-barrier `0..5` blocks + `Q ∈ {1..4}` AttnRes | FP64 oracle, `atol=1e-4` (f32), `2e-2` (bf16) | `M ∈ {1, 3, 8}` |
| `bl_message_gates` | Cross-pass `tanh` controllers (decode FP32 + prefill BF16/TF32 MMA) | FP64 oracle, `atol=3e-2` (bf16) | `M ∈ {1, 4, 8, 30, 75}` |
| `bl_proj` | Blackwell `m16n8k16` MMA multi-segment BF16 & row-FP8 (`64×32` `5 CTAs/SM` prefill) | Exact FP8 & BF16 FP64 oracles + bit-exact `M=6 vs 6×M=1` | Real 8-seg straddles incl. sandwiched `k_dyn` `[8600..8632)`, `M ∈ {1, 3, 6, 7, 8, 30, 75}` |
| `bl_proj_conv` | Blackwell `m16n8k16` MMA `wo[2304, 3072]` + 4-tap parallel `sconv` (`(c+y)/√5`) | FP64 oracle (`2e-2`) + `0` bit mismatches on conv state | `M ∈ {1, 3, 6, 7, 8, 30, 75}` |
| `bl_router` | `128 -> top-8` sigmoid + bias (decode dot + prefill BF16 MMA) | Exact index match + `1e-4` weights | `M ∈ {1, 3, 7, 8, 30, 75}` |
| `bl_head` / `bl_head_raw` | Blackwell `m16n8k16` MMA `[vocab, 2304]` + optional `30*tanh(bf16(dot)/30)` | Exact FP8 & BF16 FP64 oracles + bit-exact `M=6 vs 6×M=1` | Non-16-aligned tail `V=522` (`mod 16 == 10 == 200058 % 16`) |
| `bl_spec_sample_block` | Exact GPU target-distribution speculative sampler (`M=1..8`, greedy or `T>0` top-p) | Greedy exact + `N=4000` top-p distribution `max_prob_err = 0.004` vs FP64 | Partial/full draft acceptance + top-p nucleus binary search |
| `bl_moe_up` | Blackwell `m16n8k16` MMA NVFP4 (`HFMA2` 5-op) & MXFP8 (decode + `64×64` `4 CTAs/SM` prefill) | FP64 oracle (`4e-2`) + bit-exact `M=8 vs 8×M=1` + `0/4064` E2M1×E4M3 check | `M ∈ {1, 3, 8, 30, 128}` |
| `bl_moe_down` | Blackwell `m16n8k16` MMA NVFP4 & MXFP8 + parallel top-8 reduce + parallel `mlp_sconv` | FP64 oracle (`5e-2`) + bit-exact `M=8 vs 8×M=1` + `0`-mismatch conv state | `M ∈ {1, 3, 8, 30, 128}` |
| `bl_attn_decode` | Split-K FlashDecoding (`M≤8`) + Full-MMA FlashAttention-2 (`M>8`, `RING_CAP=2048`) | FP64 oracle + `0`-bit `conv_k/v` + `pos=1900` wraparound + `pos=8192` `tau` boundary | `M ∈ {1, 8, 30, 75, 256}` |
| `bl_df_linear` / `bl_df_swiglu_linear` | Blackwell `m16n8k16` MMA DFlash2 projections & fused SwiGLU (`K % 128 == 0`) | Exact FP8 FP64 oracles (`1e-4` linear, `2e-2` SwiGLU) | `K ∈ {2304, 4096, 6912, 9216}`, `M = 8` |
| `bl_df_conv_*` | DFlash2 2-tap dynamic grouped conv (`group_size=16`) prepare + finish/norm | FP64 oracle, `0` bit mismatches | `B = 8` |
| `bl_df_swa_attn` | DFlash2 4-warp non-causal block-8 SWA (`window=2048`, 32Q/8KV) | FP64 oracle (`3e-5` max_abs) incl. `frontier=2100` wrap | `B = 8` |
| `bl_df_topk16` | Exact 2-stage top-16 over `vocab=200058` (lower-id tie-break) | Exact match vs NumPy `lexsort` with deliberate ties | `7 × 200058` |
| `bl_df_select_path` | Rank-256 sequential Markov path selector + post-correction softcap(30.0) | Exact greedy path vs FP64 oracle | `7 × 16 × 256` |

## Stage 0 Breakthrough Roadmap (see `notes/physics_gap.json` & `notes/stack.json`)

- **RTX 5090 peak BW:** `1,792 GB/s` (text weights: `17.59 GiB`, active/tok: `~5.01 GiB` BF16 dense / `~3.36 GiB` FP8 dense)
- **Phase 1 (Complete):** Native Blood `0.0.26` engine + verified `M=1..8` Blackwell CUDA kernels + Split-K FlashDecoding + CUDA Graph replay + `33/33` golden parity
- **Phase 2 (Complete):** Native Blood + CUDA **DFlash2 parallel block-8 diffusion drafter** (`dflash.blood`, `cuda/bl_dflash.cu`, 571 MiB FP8, taps `[5, 23, 41, 48]`, single-graph draft + Markov selector) + bit-exact rollback
- **Phase 3 (Complete):** Unified **Blackwell `sm_120a` `m16n8k16` Tensor Core MMA** across MoE (NVFP4 + MXFP8 -> `1,742–2,037 GB/s`), Dense (`proj`, `wo`, `head` -> `1,668 GB/s`), and DFlash2 + single-barrier `float4` `mix` -> **`196.6 tok/s` plain M=1**, **`7.40 ms` M=8 verify (`1,081 tok/s` ceiling)**, **`274.7 tok/s` `greedy_512` aggregate (`1.52×` stock `llama.cpp` NVFP4 GGUF, `+38%` vs TensorFold v3.5)**, **`475.7 tok/s` GSM8K math**, `0/3,113` lossless mismatches.
- **Phase 4 (Complete):** Native Blood `0.0.26` OpenAI `/v1/chat/completions` streaming server (`tokenizer.blood`, `server.blood`, `bl_spec_sample_block`) — `11/11` exact `AutoTokenizer` parity, `~2.9 s` warm boot, **`275.4 tok/s`** live HTTP/SSE `greedy_512` and **`214.7 tok/s`** live HTTP/SSE `sampled_512` (`T=0.7, top_p=0.95`).
- **Phase 5 (Complete):** High-throughput **64K-context Blackwell MMA prefill engine** — `64×64` `4 CTAs/SM` MoE with 5-instruction bit-exact `HFMA2.BF16` NVFP4 dequant + `L2::evict_first`, full-MMA FlashAttention-2 (`QK^T` + `PV` + near-diagonal `sRel`), parallel 4-tap FIR convs, `RING_CAP=2048`, dual `PF1024`+`PF512` CUDA Graphs, and `65,536` default server context (`3.2 GiB` VRAM free) -> **`9,614 tok/s` at `pp1024` (`52×` vs Phase 4, `+23.1%` vs `llama.cpp`)**, **`8,529 tok/s` at `pp8192` (`+36.2%`)**, **`6,985 tok/s` at `pp32768` (`+43.6%`, `4.69 s` vs `6.74 s`)**, **`3,507`-token live HTTP needle in `461.9 ms` TTFT**, `33/33` FP8 golden + `0/33` DFlash2 lossless parity.
- **Phase 6 (Optional Next):** Multi-turn prefix KV cache reuse + Block-16/tree DFlash2 verification + structured tool-call/JSON-schema grammar constraints
