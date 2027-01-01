<p align="center">
  <a href="experiments/nvptx/results.md">
    <img src="assets/banner.png" alt="Bloodling on one RTX 5090. The experimental build with 86 GPU kernels in Blood took 39.48 s for 50 requests versus 41.56 s with CUDA C++. That's 5.0% less time, with all 12,255 output tokens matching." width="100%">
  </a>
</p>

# Bloodling

Bloodling runs **Inkling 2 Mini and DFlash2 on a single RTX 5090**. [Blood](https://blood-lang.org/) handles the tokenizer, checkpoint loading, scheduling and OpenAI-compatible HTTP/SSE endpoint. The default build uses handwritten CUDA C++ kernels. The experimental build also runs the GPU kernels in Blood. Neither server needs Python or PyTorch at runtime.

The target is a 26.4B looped mixture of experts. Bloodling keeps the native NVFP4 and MXFP8 expert weights and uses FP8 dense weights by default. The server supports greedy generation, seeded top-p sampling, reasoning output, stop sequences and a 65,536-token default context.

## Experimental all-Blood server

[All 87 GPU kernels can run in Blood](experiments/nvptx/README.md). On one RTX 5090 the tuned server averaged **38.76 seconds for 50 requests**, compared with **41.54 seconds** for Bloodling’s handwritten CUDA C++ kernels. That’s 6.7% less time. All 12,255 generated tokens matched.

In a separate run against the previous Blood server, the same requests went from 39.53 to 38.71 seconds (2.1% less time). Prefill reached 12,840 tokens/s at 1,024 tokens and the first output on a fresh 13,977-token document arrived 73 ms sooner. See the [paired runs, tradeoffs and reproduction steps](experiments/nvptx/tuning.md). The banner records the [original 86-kernel comparison](experiments/nvptx/results.md).

This opt-in FP8 build extends [xjdr-noumena’s GPU work on the Blood compiler](https://github.com/anomalyco/blood/pull/11844). It uses LLVM's PTX backend, NVIDIA's assembler and the NVIDIA driver. The default build below still uses CUDA C++. [Meet the projects behind Bloodling](#credits).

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

Measured December 31, 2026, on a 32 GB RTX 5090 under WSL2. The comparison used the same weights and alternating runs of the launch and current builds. See [all measurements and reproduction steps](notes/benchmarks.md) and the [original launch measurements](notes/launch-benchmarks.md).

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

## Credits

Two projects inspired the all-Blood experiment. [i2cjak’s blood-gpu](https://github.com/i2cjak/blood-gpu) runs a Blood compiler on an NVIDIA GPU to produce x86-64 executables. [gl00mt1t4n’s BloodSpark](https://github.com/gl00mt1t4n/bloodspark) implements tensors, automatic differentiation and neural networks in Blood. Seeing both made us ask whether we could write every GPU kernel in Blood.

- The [Blood team](https://github.com/anomalyco/blood) built the language and compiler. [xjdr-noumena’s GPU backend](https://github.com/anomalyco/blood/pull/11844) provided kernel support, PTX generation and `std.gpu`. [Bloodling’s patch](experiments/nvptx/compiler/nvvm.patch) adds 24 operations for this model.
- [Drake Stapleton’s CUDA.blood](https://github.com/drakestapleton/cuda.blood) led us to [Omega’s Inkling 2 Mini kernels](https://github.com/drakestapleton/omega-mv/tree/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2). Their work on grouping expert visits, overlapping attention reads and combining expert outputs with convolution inspired our next round of [Blood GPU optimizations](experiments/nvptx/tuning.md).
- [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) released Inkling 2 Mini. [incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) released the DFlash2 checkpoint that proposes tokens for it.
- [Ash Hart’s TensorFold skills](https://github.com/ashhart/skills/tree/main/skills/tensorfold) helped us identify bottlenecks with `breakthrough-architect` and check numerical accuracy with `kernel-contract`. Our [test suite](tests/test_kernels.py) uses his [`kernel_gate.py`](https://github.com/ashhart/skills/blob/908413252895568d7f7b4701a0a8ed4b94a6fbef/skills/tensorfold/kernel-contract/scripts/kernel_gate.py) unchanged to compare outputs and catch deliberately introduced errors.
- [satellitedown’s ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) supplied the [reference tokens and scores](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine/blob/556acc7cf42749536684854a6df820e41258f929/native/tests/golden/model/orig_kv16_chat.json) used by our [greedy decoding check](tests/verify_golden.py). The [launch benchmarks](notes/launch-benchmarks.md) also drew on ingine, [llama.cpp](https://github.com/ggml-org/llama.cpp) and [MiaAI-Lab’s TensorFold build for Inkling 2 Mini](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-5090-TensorFold).

Thanks also to the teams behind [qwengine](https://github.com/satellitedown/qwengine), [TensorFold](https://github.com/ashhart/TensorFold), [gr8](https://github.com/kindlingai/gr8), [EXLR8](https://github.com/kindlingai/exlr8), [Strata](https://github.com/Niko1221/Strata) and [QVAC Grid](https://github.com/tetherto/qvac-grid). Their work inspired the original idea of building an engine around one model and one GPU.
