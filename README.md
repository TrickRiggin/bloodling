<p align="center">
  <a href="experiments/nvptx/results.md">
    <img src="assets/banner.png" alt="Bloodling on one RTX 5090. The experimental build with 86 GPU kernels in Blood took 39.48 s for 50 requests versus 41.56 s with CUDA C++. That's 5.0% less time, with all 12,255 output tokens matching." width="100%">
  </a>
</p>

# Bloodling

Bloodling runs **Inkling 2 Mini and DFlash2 on a single RTX 5090**. [Blood](https://blood-lang.org/) handles the tokenizer, checkpoint loading, scheduling and OpenAI-compatible HTTP/SSE endpoint. The default build uses handwritten CUDA C++ kernels. The experimental build also runs the GPU kernels in Blood. Neither server needs Python or PyTorch at runtime.

The target is a 26.4B looped mixture of experts. Bloodling keeps the native NVFP4 and MXFP8 expert weights and uses FP8 dense weights by default. The server supports greedy generation, seeded top-p sampling, reasoning output, stop sequences and a 65,536-token default context.

## Experimental all-Blood server

[Bloodling can now run all 86 GPU kernels in Blood](experiments/nvptx/README.md). On the same RTX 5090, four passes per build averaged **39.48 seconds in Blood and 41.56 seconds with our handwritten CUDA kernels** for the same 50 requests. All responses, reasoning, finish reasons and token counts matched. See the [paired measurements and limits](experiments/nvptx/results.md).

This opt-in FP8 build uses a patched experimental Blood compiler, LLVM's PTX backend, NVIDIA's assembler and the NVIDIA driver. The default build below still uses CUDA C++.

## RTX 5090 results

From launch to the current default CUDA build, mean total time for 50 requests fell from **79.8 to 43.2 seconds**. Each build generated 12,255 tokens per pass. All response text, reasoning text, finish reasons and token counts matched across the four passes.

| Decode after first output | Launch, tokens/s | Current, tokens/s | Change |
| --- | ---: | ---: | ---: |
| Greedy | 262.3 | 362.0 | +38.0% |
| Sampled | 197.0 | 327.1 | +66.0% |
| Reasoning off | 232.2 | 341.4 | +47.0% |
| Mixed tasks | 296.3 | 425.1 | +43.5% |
| 8,246-token context | 162.2 | 278.8 | +72.0% |
| 32,822-token context | 123.4 | 239.6 | +94.1% |

The greedy and sampled prompts spent 2,040 of 2,048 tokens per pass on reasoning. The reasoning-off row uses the same four prompts with `reasoning_effort` set to `none`. The mixed suite adds 12 separate writing, coding, math and field-work tasks.

- **Prompt processing** reached 11,164 tokens/s at 1,024 tokens and 8,404 tokens/s at 65,536 with the drafter loaded.
- **Cold first output** on the reasoning-off prompts took 24.94 ms at the median, down from 40.66 ms.
- **Prompt reuse** cut a 13,977-token document's first output from 1.43 s cold to 1.15 ms on repeat. An edited question took 36.46 ms and reused 13,952 tokens.

Measured December 31, 2026, on a 32 GB RTX 5090 under WSL2. The comparison used the same weights and alternating runs of the launch and current builds. See [all measurements and reproduction steps](notes/benchmarks.md) and the [original launch measurements](notes/launch-benchmarks.md). The banner shows the separate [Blood GPU vs. CUDA C++ comparison](experiments/nvptx/results.md).

## Build and run

Use Linux or WSL2 with an NVIDIA Blackwell GPU supporting `sm_120a`, CUDA Toolkit 13.4, Blood 0.0.26, Clang 16+ and LLD. Put `nvcc` on `PATH` or point `CUDA_DIR` at the toolkit. Supply the original Inkling 2 Mini and DFlash2 safetensors directories with the tokenizer in the target directory.

```bash
export INKLING_MODEL_DIR=/path/to/Inkling-2-Mini
export INKLING_DFLASH_DIR=/path/to/Inkling-2-Mini-DFlash2

bash cuda/build.sh
blood check
blood test --engine vm
blood build --release -o ./bloodling_bin
export LD_LIBRARY_PATH="$PWD/cuda/build:$LD_LIBRARY_PATH"

./bloodling_bin serve "$INKLING_MODEL_DIR" "$INKLING_DFLASH_DIR" 18090 fp8 127.0.0.1 65536 cache
```

Rebuild both the Blood binary and the CUDA library when updating. The internal rollback interface changed.

From a second terminal, check `GET /health` or `GET /v1/models` and stream a response.

```bash
curl -N http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Inkling-2-Mini","messages":[{"role":"user","content":"Explain speculative decoding in three sentences."}],"reasoning_effort":"none","temperature":0,"stream":true,"stream_options":{"include_usage":true},"prompt_cache_key":"demo"}'
```

### Prompt cache

Repeat the same request and inspect `usage.prompt_tokens_details.cached_tokens` in the final usage event. A full hit counts the whole prompt. A follow-up or edit may reuse a shorter aligned prefix. Sampling runs again on every request.

- The cache holds the **previous prompt only** and adds about 530 MiB of GPU storage. New requests replace the previous entry. Matching keys alone cannot cause a hit.
- Use a stable `prompt_cache_key` for a conversation. The default key is empty. A new key forces a cold start. To disable cross-request reuse and release the checkpoint allocation, start the server with `no-cache` in the last position.
- This is a single-stream server for a trusted local client. It processes requests serially. It has no built-in authentication. The context budget includes the rendered prompt, generation and eight reserved verification slots.

## How it works

The GPU proposes seven tokens and selects between one and eight rows of target verification each round. It checks every accepted token against the target. Sampled rounds can replay at full width to preserve the seed. Prefill reuses captured graphs for common lengths and saves the sliding attention windows and convolution history needed to resume from a prefix.

[Architecture and cache behavior](notes/ARCHITECTURE.md) · [Test and benchmark instructions](notes/benchmarks.md#reproduce-the-comparison) · [MIT license](LICENSE)
