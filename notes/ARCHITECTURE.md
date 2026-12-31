# How Bloodling runs Inkling 2 Mini

Blood 0.0.26 handles model loading, the tokenizer, HTTP, GPU scheduling and response streaming. CUDA 13.4 handles tensor math and device state on a nonblocking stream. Python is only used for testing and measurement.

The server processes one request at a time. Graphs, scratch buffers, the active KV state and the previous prompt all belong to that one execution stream. Concurrent clients must queue. Parallel requests would need separate state and scratch ownership.

## Model and precision

- `safetensors.blood`, `weights.blood` and `dflash.blood` load the target and draft checkpoint files through memory mapping. The default converts selected dense matrices to row-scaled FP8 on the GPU. The BF16 option leaves those matrices in BF16. Both modes retain the checkpoint's NVFP4 and MXFP8 experts.
- `config.blood` runs layers 0–5 once, 6–17 three times and 18–23 once. Those 48 visits have independent attention and convolution histories. Visits 5, 23, 41 and 48 produce the hidden states used by DFlash2.
- The model has 24 query heads and eight KV heads of width 128. Forty visits use a 1,024-token sliding window and eight use full attention. A 2,048-row ring holds one live window and a complete incoming prefill chunk.
- The output head scores 200,058 tokens. The drafter uses the raw head and applies its soft cap after the rank-256 correction. Greedy verification uses the target's capped logits. All eight verification widths keep the target's reduction order.

## One generation round

1. The host submits the current token and its absolute position. DFlash2 proposes seven tokens using a single eight-row block. Each step in its path selection scores all 16 candidates in parallel, preserving the reduction tree and tie order.
2. The selector estimates how far to verify. At position `i` it computes `z[i] = sum(exp(score - best_score))` over the 16 corrected scores. At the first cumulative product above 3.5 it selects `i + 1` target rows, using zero-based indexing. Otherwise it selects all eight. Confidence only controls the work scheduled.
3. A CUDA graph SWITCH node dispatches one of eight target paths. The draft IDs already occupy the target input buffer beside the anchor. A greedy round emits the matching prefix and one target prediction. A short verification can end early, and the next round starts with that prediction.
4. For sampling, a block of threads processes each verified distribution independently. The original 18-step top-p cutoff and seeded draws keep their order. Each lane caches up to 32 candidates and rescans on overflow, so this optimization never truncates the candidate set. The first rejection determines the accepted prefix and correction token.
5. If all verified rows accepted their drafts and the block was short, restore the convolution state and replay the full block with the same seed before returning any token. This keeps random draws in their original slots. The fixed-width joint graph also works when the conditional graph is unavailable.
6. One readback returns the proposals and results. Before the next round, restore three live convolution taps at the commit point and project only committed hidden states into the draft cache. Rejected positions are in the future and cannot be attended to. They are overwritten before becoming visible.

The `spec` CLI deliberately keeps separate proposal and eight-row verification graphs for timing and comparison with sequential generation. The server's adaptive path is measured over HTTP.

## Prefill

The host uploads the token IDs once. A GPU cursor feeds 1,024- and 512-row graphs plus 18 smaller shapes from 16 through 448. The final chunk can round up when the shape fits the allocated context. Causal attention hides padding, state updates use the real length, and the output head reads only the last real row. Missing graph shapes run eagerly. Tails of eight or fewer rows preserve the decode path.

DFlash2 projects up to 1,024 prompt rows per call. Long prompts only need the surviving context windows, including the rewind history and any saved message boundary. The same buffers support short commits during generation.

| CUDA file | Work in the hot path |
| --- | --- |
| `bl_dense.cu` | One thread block per residual query. Specializations cover zero through five prior blocks. Dense prefill overlaps matrix loads, and message gates reuse normalized BF16 input. |
| `bl_moe.cu` | Group the top eight assignments per token once for both expert projections. Decode uses bitsets. Prefill uses parallel prefix sums and 32-token tiles through 256 rows, then 64-token tiles. The packed weights expand for BF16 tensor-core operations. |
| `bl_attn.cu` | Prefill uses 64 query rows by 32 keys, double-buffered key/value loads and relative terms only within range. Decode keeps eight splits and four warps per split. Narrow blocks read more keys ahead. Sliding attention stages positions and biases and skips empty stripes. |
| `bl_dflash.cu` | Five draft layers, grouped convolutions, rotary position encoding, sliding attention, top-16 lookup and path selection. |
| `bl_mem.cu` | CUDA stream and graph lifetime, shared buffers, cursor updates and convolution rollback. |

## Reusing the previous prompt

`serve` defaults to `cache`. Only the last successfully processed prompt is eligible. A different `prompt_cache_key` forces a miss. The key is a partition hint, never evidence that tokens match. A common leading message can skip tokenization only if its role, name, text and reasoning content match under the same reasoning template. Actual reuse still compares rendered token IDs.

- **Exact repeat.** Restore the saved windows and final three convolution rows. The original final logits remain in the one-token buffer. The next request applies its own seed and sampling settings.
- **Follow-up or edit.** Restart at a valid 64-token checkpoint in the last 512 prompt tokens. Replay the final tile when necessary to recover logits or preserve the original small-tail path. A shorter descendant cannot recover older rows evicted by its parent.
- **Shared instructions.** If a long final document would evict the message boundary, save a separate checkpoint. Prefer the end of a system prefix of at least 512 tokens, otherwise use the boundary before the last message. Round down to 64 tokens. Restore and seed the rolling history from that checkpoint when necessary.
- **Miss.** Start from zero if no safe checkpoint survives. Unchanged full-attention rows remain in place on a hit. Prefill or generation errors invalidate reuse. Responses are always generated fresh.

The extra GPU checkpoint buffer uses 400 MiB for target windows, 90 MiB for draft windows and 40.21875 MiB for the convolution histories. The host retains the previous rendered messages and IDs. Use `no-cache` to disable cross-request retention. Both streaming and non-streaming usage include `prompt_tokens_details.cached_tokens`. Include `stream_options.include_usage` to receive streaming usage.

## Verification

The [benchmark notes](benchmarks.md) describe the measurements. [Kernel tests](../tests/test_kernels.py) use independent NumPy references with operation-specific tolerances, exact ID and state checks, and deliberately corrupted controls. [Golden tests](../tests/verify_golden.py) check sequential and speculative token IDs. [Server tests](../tests/test_server.py) cover seeded sampling, tokenizer parity and HTTP. [Prefix tests](../tests/test_prefix_cache.py) compare complete responses from separate cold and warm servers.

The [launch design and original contract table](https://github.com/TrickRiggin/bloodling/blob/6011bea986ad313fc6616af18a0fa2d9f4b396da/notes/ARCHITECTURE.md) explain the early kernel choices. The JSON files in this directory record the initial research plan. Their targets are historical estimates.
