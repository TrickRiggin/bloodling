# Bloodling

A clean-room, zero-Python **Blood `0.0.26` + Blackwell CUDA 13.4 (`sm_120a`)** LLM inference engine built for **Thinking Machines Inkling 2 Mini** (26.4B native NVFP4/MXFP8 looped MoE) + **DFlash2** parallel block-8 diffusion speculative decoding on an NVIDIA RTX 5090.

## Architecture

- **Blood `0.0.26` owns the entire engine host, tokenizer, and OpenAI HTTP/SSE server** (`4,168` LOC, zero `std.Unsafe`, zero Python at serve time):
  - `safetensors.blood` — Native Blood safetensors binary header & JSON index parser (parses all 1,244 Inkling + 81 DFlash2 tensors natively in Blood)
  - `tokenizer.blood` — Native Blood o200k BPE tokenizer (`200,058` vocab + `424,413` integer-keyed merges loaded in `111 ms`), exact 7-branch o200k pre-tokenizer, streaming UTF-8 decoder, and Inkling 2 Mini chat template (`reasoning_effort` / `enable_thinking`)
  - `server.blood` — Native Blood `std.sys.Net` + `std.json.Cursor` OpenAI-compatible HTTP/1.1 + SSE streaming server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `reasoning_content` / `content` splitting, streaming holdback `stop` sequences, `usage.completion_tokens_details.reasoning_tokens`)
  - `config.blood` — Inkling 2 Mini hyperparameters & 48-visit looped execution planner (`0..5`, `6..17` × 3 passes, `18..23`, taps at `5, 23, 41, 48`, `RING_CAP=1040`)
  - `weights.blood` — Blood-driven GPU weight loader streaming directly from `mmap` -> VRAM with on-GPU FP8 row conversion (`wproj`, `wo`, `unembed`) and NVFP4 scale factor prep
  - `engine.blood` — KV cache manager (40 sliding rings + 8 full caches + 48×4 conv states with bit-exact speculative rollback), 48-visit forward loop (`M = 1..8`), and Blood-captured CUDA Graphs
  - `dflash.blood` — Native Blood DFlash2 loader, 5-layer context KV ring manager, and Blood-captured parallel block-8 diffusion drafter + Markov candidate selector
  - `cuda_ffi.blood` — Typed `extern service BlCuda` bindings over opaque `u64` device handles
- **Blackwell CUDA 13.4 (`cuda/*.cu`, `-gencode arch=compute_120a,code=sm_120a`) owns only the stateless math kernels** (`libbloodling_cuda.so`, `0` bytes spill stores/loads across every kernel):
  - `bl_mem.cu` — Memory, `mmap` streaming on non-blocking stream, FP8 quant, CUDA Graph wrappers, bit-exact speculative rollback
  - `bl_moe.cu` — Unified Blackwell `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core routed MoE for **all `M ∈ 1..8`** (exact BF16 decode of NVFP4 `e2m1 × e4m3` and MXFP8 `e4m3 × ue8m0`, `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B` evict-first streaming loads, warp-ballot expert-coalesced grouping -> **`1,742–2,037 GB/s`** cold 4-slab DRAM bandwidth, 0-bit exact between `M=8` and `8×M=1`)
  - `bl_dense.cu` — Vectorized `float4` single-barrier AttnRes `mix`, parallel cross-pass message gates (weight-reused `mg_apply`), Blackwell `m16n8k16` Tensor Core MMA `proj` (`1,316 GB/s`, 8-segment straddle-safe), `wo+sconv` (`1,096 GB/s`), and `head`/`head_raw` (`1,668 GB/s` = 93% peak), warp-parallel top-8 router, and `bl_spec_sample_block` (exact GPU top-p + Leviathan/Chen Gumbel-Max speculative rejection sampler)
  - `bl_attn.cu` — 8-split × 4-warp Split-K FlashDecoding (`32×` KV parallelism/head, sliding static-conv + full dynamic-conv + rel logits + sink + gate)
  - `bl_dflash.cu` — Blackwell `m16n8k16` Tensor Core MMA DFlash2 linear & fused SwiGLU kernels, 2-tap dynamic grouped convs (`group_size=16`), NeoX RoPE (`theta=10000`), 4-warp non-causal block-8 SWA (`window=2048`), exact 2-stage top-16 over 200,058 vocab, and rank-256 Markov path selector (`softcap=30.0` after correction)

## Verified Benchmarks (Oak WSL2, RTX 5090 32 GB, FP8 Dense + Native NVFP4/MXFP8 MoE)

- **VRAM footprint:** `16,985 MiB` (target only) / `17,557 MiB` (target + DFlash2 FP8 drafter `571 MiB`), warm load `2.6 s` (`16.4 s` cold page-cache)
- **Official PyTorch Golden (`orig_kv16_chat.json`):** **`33/33` exact greedy tokens** (`PREFILL_TOP1=200001 LOGIT=27.4948` vs `27.4948`) in **both FP8 and BF16**, **`0/33`** lossless speculative mismatches
- **End-to-end lossless parity:** **`0/3,113` mismatches** across all 9 benchmark prompts (`3,104` generated tokens)
- **CUDA Graph ceilings:** Plain `M=1` **`196.6 tok/s`** (`5.09 ms/step`, up from `167.0 tok/s` pre-MMA); `M=8` verify **`7.40 ms/step` (`1,081.3 tok/s` ceiling**, down from `12.30 ms/step` pre-MMA)

### Engine Shootout on Oak's RTX 5090 (`greedy_512`: 4 matched prompts × 512 greedy tokens = 2,048 tokens)

| Engine (same RTX 5090) | Quant / Draft | `chat-trench` | `chat-cooling` | `code-parser` | `code-ring` | **4-Prompt Aggregate** | vs Stock GGUF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock `llama.cpp` `b13810`** (CUDA 13.5) | `ggml-org` NVFP4 GGUF (`16.41 GiB`), plain | `181.0` | `180.8` | `181.2` | `181.2` | **`181.1 tok/s`** (`tg512: 185.7`) | `1.00×` |
| **Bloodling Plain `M=1`** (Blood + CUDA MMA) | Native NVFP4/MXFP8 + FP8 dense, no draft | `180.4` | `181.0` | `179.7` | `179.8` | **`180.2 tok/s`** (`32–256t: 187–197`) | `1.00×` |
| **TensorFold v3.5 + DFlash2** (Dec 3 ref) | NVFP4 + DFlash2 | `184.1` | `180.2` | `215.1` | `223.6` | **`199.4 tok/s`** | `1.10×` |
| **Bloodling MMA + DFlash2** (Live HTTP/SSE) | Native NVFP4/MXFP8 + FP8 + DFlash2 B=8 (`T=0`) | **`234.5`** | **`239.2`** | **`319.7`** | **`335.2`** | **`275.4 tok/s`** (`sampled_512`: **`214.7`**) | **`1.52×`** (`+38%` vs TF v3.5) |
| **`ingine`** (C++20/CUDA, Dec 3 ref) | Abliterated ckpt + C++20/CUDA spec | `381.3` | `386.9` | `562.7` | `577.3` | **`462.0 tok/s`** | `2.55×` |

### Bloodling Pre-MMA vs Blackwell MMA Progress (`0` lossless mismatches on every prompt)

| Workload | Pre-MMA + DFlash2 | **Blackwell MMA Plain M=1** | **Blackwell MMA + DFlash2** | MMA Gain | Mean Accept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Golden prompt (`32` tok) | `260.9 tok/s` | `197.1 tok/s` | **`380.0 tok/s`** | `+45.6%` | `4.25 tok/step` |
| Golden prompt (`256` tok) | `170.7 tok/s` | `190.4 tok/s` | **`349.0 tok/s`** | `+104.5%` | `3.67 tok/step` |
| Math / GSM8K (`256` tok) | `250.8 tok/s` | `186.6 tok/s` | **`475.7 tok/s`** | `+89.7%` | `5.12 tok/step` |
| Systems Prose (`256` tok) | `211.3 tok/s` | `188.3 tok/s` | **`342.8 tok/s`** | `+62.2%` | `3.66 tok/step` |
| Coding / Red-Black Tree (`256` tok) | `225.1 tok/s` | `189.5 tok/s` | **`283.5 tok/s`** | `+25.9%` | `2.98 tok/step` |

- **Timing breakdown per speculative round (MMA):** DFlash2 block-8 draft `1.05–1.35 ms`, M=8 target verify `9.25–9.73 ms` (`7.40 ms` warm graph ceiling = `1,081 tok/s`), rollback + DFlash2 KV commit `0.06–0.11 ms` (no redundant host sync).

## OpenAI-Compatible Endpoint (`bloodling serve`, Zero Python)

```bash
# Start native Blood HTTP/1.1 + SSE server on loopback (boots in ~2.9 s with all 3 CUDA Graphs!)
./scripts/oak.sh "./bloodling_bin serve /home/austi/models/hf/Inkling-2-Mini /home/austi/models/hf/Inkling-2-Mini-DFlash2 18090 fp8 127.0.0.1 16384"

# Stream a response with curl (supports temperature=0 lossless greedy OR temperature>0 exact top-p spec!)
curl -N http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Inkling-2-Mini","messages":[{"role":"user","content":"Explain Blackwell L2 cache hints in 3 bullets."}],"temperature":0.0,"reasoning_effort":"none","stream":true,"stream_options":{"include_usage":true}}'
```

## Build, Test & Run (Oak WSL2 RTX 5090)

```bash
# Sync from Sequoia -> Oak WSL2, compile CUDA + Blood, and run full FP64 kernel-contract gate
./scripts/oak.sh "./cuda/build.sh && blood check && blood test --engine vm && blood build --release -o ./bloodling_bin && ~/vllm/.venv/bin/python tests/test_kernels.py"

# Verify official Inkling 2 Mini PyTorch golden (plain M=1, DFlash2 speculative, and BF16)
./scripts/oak.sh "~/vllm/.venv/bin/python tests/verify_golden.py fp8 && ~/vllm/.venv/bin/python tests/verify_golden.py fp8 --spec && ~/vllm/.venv/bin/python tests/verify_golden.py bf16"

# Verify native Blood o200k tokenizer parity, GPU top-p sampler, and live OpenAI HTTP/SSE server
./scripts/oak.sh "~/vllm/.venv/bin/python tests/test_server.py"

# Interactive terminal demo with DFlash2 speculative decoding
./scripts/oak.sh "~/vllm/.venv/bin/python scripts/chat_demo.py 'Explain why running an LLM in Blood + CUDA on a 5090 is wild.'"
```
