# Blood GPU vs. the Bloodling CUDA release

This is the [original 86-kernel build](https://github.com/TrickRiggin/bloodling/tree/766bae5ad15b85ee71515ea6d803519c52a8dd9a/experiments/nvptx) shown in the README banner. See [the follow-up measurements](tuning.md) for the current server.

**The all-Blood server finished the same 50 requests in 39.48 seconds, down from 41.56 seconds with our CUDA C++ kernels.** That is 5.0% less time per pass. The slowest Blood pass finished before the fastest CUDA pass. Every response matched.

[Reproduce the experiment](https://github.com/TrickRiggin/bloodling/blob/766bae5ad15b85ee71515ea6d803519c52a8dd9a/experiments/nvptx/README.md#reproduce-the-comparison) · [All 50 requests and 144 kernel shapes](measurements.md) · [CUDA reference](https://github.com/TrickRiggin/bloodling/tree/d1ba1e0bd685222bf896cb4d97f510b86de09d89)

December 31, 2026 · one RTX 5090, 32 GB · WSL2 · Inkling 2 Mini 26.4B and DFlash2 · 65,536 context · FP8 dense, native NVFP4 and MXFP8 experts · one client

## The actual chat server

The client streamed 12,255 generated tokens per pass, including 6,120 reasoning tokens. The 234,915 prompt tokens included 141,800 reused tokens. Mean complete request times favored Blood on 49 of 50 cases. CUDA was faster on the cold short document (66.00 vs. 69.07 ms).

| Pair | Order | CUDA, s | Blood, s | Time change |
| ---: | --- | ---: | ---: | ---: |
| 1 | CUDA first | 41.5301 | 39.5072 | -4.9% |
| 2 | Blood first | 41.5640 | 39.4197 | -5.2% |
| 3 | Blood first | 41.5729 | 39.4876 | -5.0% |
| 4 | CUDA first | 41.5597 | 39.5094 | -4.9% |
| | **Mean** | **41.5567** | **39.4810** | **-5.0%** |

**Same host compiler.** We also [rebuilt the unmodified CUDA server](same_host.py) using the experimental Blood compiler and the same release CUDA library. Two additional passes per build in CUDA, Blood, Blood, CUDA order averaged 41.55 s for CUDA and 39.48 s for Blood (5.0% less time). All outputs and counts matched the release. These four passes are separate from the table above.

Each pass used a newly started process and one excluded warm-up request. Time is the sum of the client-observed request durations, including the final event. Boot and model loading are excluded. Four passes per build are repeats of one workload. They provide a local repeatability check.

| Streaming workload | Cases | CUDA tok/s | Blood tok/s | Rate change | CUDA first, ms | Blood first, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 4 | 376.8 | 394.7 | +4.8% | 33.48 | 30.97 |
| Sampled | 4 | 341.5 | 365.5 | +7.0% | 33.25 | 30.58 |
| Reasoning off | 4 | 358.6 | 375.2 | +4.6% | 24.23 | 21.89 |
| Mixed | 12 | 439.3 | 458.5 | +4.4% | 27.67 | 25.12 |
| 8,246-token prompt | 1 | 293.0 | 312.8 | +6.7% | 694.50 | 649.27 |
| 32,822-token prompt | 1 | 244.7 | 259.7 | +6.1% | 2,987.13 | 2,805.96 |

First output is the median time from HTTP submission to the first nonempty text or reasoning event. Decode rate divides the sum of completion tokens minus one per request by the total time from first to last nonempty event. Events can contain multiple tokens. Each of the first two rows includes 2,040 reasoning tokens out of 2,048 per pass. Sampling uses temperature 0.7, top-p 0.95 and seed 1234. The third row uses the same four prompts with reasoning disabled.

## Prefix reuse

Median first output for the same long field note and its follow-ups. Both builds use the previous-prompt cache and reuse exactly the same tokens. A repeated prompt still runs generation.

| Operation | Prompt | Reused | CUDA, ms | Blood, ms |
| --- | ---: | ---: | ---: | ---: |
| First request | 13,977 | 0 | 1,383.72 | 1,332.11 |
| Exact repeat | 13,977 | 13,977 | 0.98 | 0.85 |
| Follow-up | 14,000 | 13,952 | 36.36 | 31.47 |
| Edited question | 13,977 | 13,952 | 34.74 | 29.66 |

The separate [cache test](../../tests/test_prefix_cache.py) compared **70 pairs** with cache disabled in CUDA and enabled in Blood. It exercised changes of session key, early edits, repeated and revised system messages, wraparound, a long generation and prompts up to 65,001 tokens. All answers matched. The non-streaming repeat and invalid request checks passed as well.

## Prompt processing

Synchronized through the first prediction, with the DFlash2 context projection included. Each length uses a deterministic synthetic token sequence and starts without reuse. Four fresh processes per build each ran one warm-up and two measured sweeps in the same order. Rates use the median elapsed time for each length, excluding HTTP and tokenization.

| Prompt tokens | CUDA tok/s | Blood tok/s | Rate change |
| ---: | ---: | ---: | ---: |
| 9 | 646.9 | 745.3 | +15.2% |
| 25 | 1,505.3 | 1,722.6 | +14.4% |
| 64 | 3,330.1 | 3,685.5 | +10.7% |
| 128 | 5,443.3 | 5,770.9 | +6.0% |
| 256 | 8,023.1 | 8,330.8 | +3.8% |
| 512 | 10,176.3 | 10,155.8 | -0.2% |
| 1,024 | 11,885.7 | 12,127.3 | +2.0% |
| 2,048 | 11,321.8 | 11,792.1 | +4.2% |
| 8,192 | 10,947.0 | 11,437.1 | +4.5% |
| 32,768 | 9,884.4 | 10,269.7 | +3.9% |
| 65,536 | 8,728.6 | 9,030.8 | +3.5% |

## Drafting

These isolated decode runners use the same patched host compiler for both implementations. Each process runs a warm-up and three measured sweeps. Two fresh processes per build ran in CUDA, Blood, Blood, CUDA order for each mode. Rate uses total generated tokens after the first prediction divided by total decode time. Counts show one sweep.

| Mode | CUDA tok/s | Blood tok/s | Rate change | Output | Draft rounds | Rows verified | Drafts accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-token input | 227.0 | 240.5 | +6.0% | 964 | 0 | 0 | 0 |
| Chunked, target only | 226.9 | 240.7 | +6.1% | 967 | 0 | 0 | 0 |
| DFlash2, fixed eight | 554.0 | 569.9 | +2.9% | 967 | 196 | 1,568 | 778 |
| DFlash2, adaptive | 564.9 | 586.5 | +3.8% | 967 | 209 | 1,294 | 765 |
| Six-request reuse test | 313.8 | 334.0 | +6.4% | 1,445 | 573 | 2,086 | 869 |

**Adaptive DFlash2 ran at 2.44× target-only speed in Blood and 2.49× in CUDA** on the five prompts. Use the chunked target-only row as the baseline. It loads the same drafter and consumes the same prompt chunks. The target-only, fixed and adaptive modes produced the same 967 output tokens, ID for ID. Counts of accepted proposals include any truncated at the generation limit.

The single-token diagnostic ingests the prompt one token at a time. Both implementations produced 964 tokens there, and both differed from the chunked path on three of five prompts. The two ingestion paths are numerically distinct. The six-request cache runner uses different inputs and reused 7,965 tokens per sweep.

## Where the time went

A different way of splitting work across the GPU mattered more than the source language in some kernels. For example, the first Blood token selector took 59.26 µs on eight rows. Splitting each row across more blocks cut it to 3.73 µs. Our CUDA release took 13.80 µs, and CUDA using the same tiling strategy took 4.37 µs.

| Isolated operation | Release CUDA, µs | Blood, µs | Additional CUDA control, µs |
| --- | ---: | ---: | ---: |
| Top token, 8 × 200,058 | 13.80 | 3.73 | 4.37 |
| Router, 8 × 128 | 5.20 | 3.79 | 3.66 |
| Draft window, 8 × 2,048 | 54.21 | 47.10 | 47.32 |
| Top-p, sparse scores, 8 × 200,058 | 193.69 | 63.47 |  |
| Ring attention, 8 × 2,048 | 31.43 | 28.11 |  |
| Full attention, 8 × 8,905 | 147.41 | 156.96 |  |
| NVFP4 experts, 1,024 rows, 128 experts | 1,059.54 | 1,148.79 |  |
| MXFP8 experts, 1,024 rows, 128 experts | 1,079.70 | 1,163.79 |  |

The release still wins on several heavy operations, including large expert batches. The additional controls use corresponding algorithms for selection, routing and draft attention. Times are medians of 24 rounds on synthetic buffers. Their relative contribution depends on the prompt and the generated sequence. See [the full tables](measurements.md#all-kernel-timings) for every win and loss.

## What matched

- **All eight HTTP passes** matched request and response hashes, including reasoning, counts, reuse and finish reasons.
- **Separate instrumented replay** checked every one of the 12,255 emitted token IDs, including reasoning and terminal tokens, plus all 28,812 draft proposals, accepted counts and bonus IDs across 4,116 rounds. It matched the timed responses. The normal executable has no token tracing.
- **340,098,600 FP32 scores** were finite and bit-identical. We checked all 200,058 vocabulary entries after 42 prompt lengths from 1 to 65,536, plus 1,658 positions in the single-token replay. These are separate diagnostics. The chat benchmark did not dump logits.
- **978 isolated draft rounds** matched all proposals, verification widths, verified IDs and output IDs in the fixed, adaptive and cache audits.
- **66,474 kernel comparisons** across 16 groups matched 2,138,271,212 bytes per side with guard and output-fill checks. An independent comparison rejected a deliberate change in a packed sample from each group and in the full 65,536-token vocabulary output.

## Scope and limitations

- The project uses the [experimental Blood GPU compiler](https://github.com/anomalyco/blood/pull/11844) with [24 additional typed operations](compiler/nvvm.patch). The server's 86 GPU kernels are Blood source. LLVM emits PTX and NVIDIA's `ptxas` produces GPU code. The running Blood process mapped the NVIDIA driver, with no `libbloodling_cuda.so` or `libcudart` in its loaded libraries. The release mapped both.
- The default server uses stock Blood 0.0.26 for the host and our own handwritten CUDA library. The experiment changes the compiler, some kernel schedules and the way graphs are launched. These numbers apply to these implementations on this model and GPU. They cannot rank languages, other engines or NVIDIA's libraries.
- The experiment supports FP8 server mode. Multi-client throughput, other hardware and other checkpoints remain unmeasured. NVIDIA Compute Sanitizer could not initialize the WDDM debugger interface on this WSL2 host. The byte and guard checks passed. Device memory safety remains unverified by that tool.

<details>
<summary>Input checksums and untimed audit fingerprints (SHA-256)</summary>

```text
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  Inkling-2-Mini/model-00001-of-00001.safetensors
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  Inkling-2-Mini/tokenizer.json
217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee  Inkling-2-Mini-DFlash2/model.safetensors
b90a792818269df1fe519a7a9dedd6693c4cb3882a906ac7fb3293bb1bd96820  prefill scores
b17ddf613a30771a9e0492da952763db8485380ed2f5ba0b1bb6d7d9a2e3493f  sequential scores
56432f67c9edb9f2bd01c5218ba7036f4ba3efd2e4a40dcd87276e623a7db83c  raw chat token and proposal trace
```

</details>

**TL;DR** Bloodling ran the whole tested chat path in Blood and finished about two seconds sooner per 50 requests. The experiment is optional. The default CUDA build remains available unchanged.
