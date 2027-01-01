# Bloodling with Blood GPU kernels

This is the opt-in FP8 server for Inkling 2 Mini and DFlash2. It runs the tokenizer, HTTP server, scheduler, checkpoint loader and all 87 GPU kernels in Blood. The default [Bloodling build](../../README.md#build-and-run) still uses the handwritten CUDA library. See the [latest RTX 5090 measurements](tuning.md) and the [original 86-kernel comparison](results.md).

## What “all Blood” means

- The server uses Blood source for the CPU and GPU. There is no handwritten PTX in the kernels, no C++ shim, no Python process and no `libbloodling_cuda.so`. The application package has an empty FFI declaration.
- The **compiler is experimental**. [xjdr-noumena's Blood GPU work](https://github.com/anomalyco/blood/pull/11844) supplies the kernel language, NVPTX backend and `std.gpu`. [This patch](compiler/nvvm.patch) adds 24 typed operations for this workload and lowers the math and warp operations used here through LLVM intrinsics. The [upstream MIT license](compiler/LICENSE) accompanies the patch.
- NVIDIA still supplies the assembler and the driver. LLVM produces PTX, `ptxas` assembles it for `sm_120a`, and Blood embeds that GPU binary in the host executable. At runtime [`std.gpu`](https://github.com/anomalyco/blood/blob/324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f/std/gpu.blood) dynamically loads `libcuda.so.1` to allocate memory, capture graphs and launch kernels.
- This is a comparison of two Bloodling implementations. Both use the same model, precision and request policy. The kernel schedules, graph dispatch and host compilers differ. The release CUDA code is specific to this project.

## What the compiler needed

The upstream GPU backend already handles kernel launches and execution on NVIDIA GPUs. Bloodling needed a way to express specific instructions from Blood. The [compiler patch](compiler/nvvm.patch) extends the GPU library, recognizes those calls in the compiler and emits typed LLVM operations. LLVM selects the PTX instructions.

| Capability | Use in this model |
| --- | --- |
| Matrix loads and BF16 or TF32 multiply-accumulate | [Prompt projections](gpu/prefill_dense.blood), [message gates](gpu/prefill_gate.blood) and [expert blocks](gpu/moe.blood) use Tensor Cores. |
| Packed FP4, FP8 and BF16 operations | [Expert kernels](gpu/prefill_moe.blood) unpack the original weights inside each tile. |
| Vector memory access, shared memory and asynchronous copies | [Prompt attention](gpu/prefill_attention.blood) overlaps loading the next keys and values with the current computation. |
| Explicit conversion, rounding and math operations | [Attention](gpu/attention.blood) and [sampling](gpu/sample.blood) preserve the numerical choices of the reference. |

The [top-token reduction](gpu/tiled.blood) shows why scheduling matters. A single row has 200,058 scores. The final version splits the scan across 256 blocks and merges their winners, preserving the lowest ID on ties. The [CUDA control](verify/tiled.cu) uses the same idea.

## Build only the Blood server

Tested on a 32 GB GeForce RTX 5090, Ubuntu 24.04 under WSL2, driver 621.01. The measured toolchain uses Blood 0.0.26 as the bootstrap compiler, host Clang and LLD 18, LLVM/Clang 23.1.8 with NVPTX support for device compilation, and NVIDIA `ptxas` 13.4.92. The scripts also use Bash, Python 3.12, curl, patch, tar, coreutils and readelf. The server does not need `nvcc`.

Run these commands at the repository root. Substitute the two local model paths.

```bash
export INKLING_MODEL_DIR=/path/to/Inkling-2-Mini
export INKLING_DFLASH_DIR=/path/to/Inkling-2-Mini-DFlash2
export BLOOD_GPU_BUILD="$HOME/.cache/bloodling/nvptx"
export BLOOD_NVPTX_CC="$(command -v clang-23)"
export BLOOD_PTXAS="$(command -v ptxas)"

bash experiments/nvptx/bootstrap.sh
bash experiments/nvptx/build.sh server

"$BLOOD_GPU_BUILD/bin/bloodling_bin" serve \
    "$INKLING_MODEL_DIR" "$INKLING_DFLASH_DIR" 18090 fp8 127.0.0.1 65536 cache
```

The target directory supplies `model-00001-of-00001.safetensors` and `tokenizer.json`. The draft directory supplies `model.safetensors`. These are the original checkpoints used by the default server. The MTP file is unused.

The bootstrap downloads [this exact compiler revision](https://github.com/anomalyco/blood/tree/324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f), checks its SHA-256, and builds a private compiler and standard library under `BLOOD_GPU_BUILD`. It leaves the installed Blood toolchain alone. For an offline rebuild set `BLOOD_GPU_SOURCE` to the same codeload tarball before running the script. Compiler workspaces and diagnostic files stay under the build directory.

Use the [same HTTP client](../../README.md) as the release. The experiment supports `serve` with FP8 dense layers, native NVFP4 and MXFP8 experts, greedy or seeded top-p output, streaming, reasoning, stop strings and `cache` or `no-cache`. It serves one request at a time. Bind it to loopback for a trusted local client. The ordinary CLI subcommands and the BF16 dense option remain available in the release binary.

## Reproduce the comparison

Stop the interactive server first. The comparison needs the ordinary CUDA build, a C++17 host compiler, a CUDA toolkit with `nvcc` and the CUDA driver development library. Keep the environment above, and set `CUDA_DIR` to the toolkit root if it is outside the usual installation. The test scripts start temporary loopback servers and stop the processes they start. Each suite requires a fresh output directory. The audited runs write several GB of scores.

```bash
bash cuda/build.sh
blood check
blood test --engine vm
blood build --release -o ./bloodling_bin
bash experiments/nvptx/build.sh all

out="$(mktemp -d "$BLOOD_GPU_BUILD/run.XXXXXXXX")"
bash experiments/nvptx/check-kernels.sh "$out/kernels" 24
python3 experiments/nvptx/benchmark.py audit   "$out/audit"
python3 experiments/nvptx/benchmark.py http    "$out/http"
python3 experiments/nvptx/benchmark.py cache   "$out/cache"
python3 experiments/nvptx/benchmark.py prefill "$out/prefill"
python3 experiments/nvptx/benchmark.py decode  "$out/decode"
python3 experiments/nvptx/trace_rounds.py "$out" --experts
python3 experiments/nvptx/same_host.py "$out"
python3 experiments/nvptx/summarize.py "$out"
```

| Test | What it checks |
| --- | --- |
| `check-kernels.sh` | 16 groups of deterministic comparisons against the CUDA library or independent controls. Guard bytes surround allocations. Distinct output fills catch unwritten values. The harness checks whole buffers in memory, compares the saved byte streams again with `cmp` and subjects a packed sample from each group to the [planted-fault gate](../../tests/kernel_gate.py). Use zero rounds for correctness only. |
| `audit` | All 200,058 FP32 scores after 42 prompt lengths, also after every position in a separate single-token replay. Rejects nonfinite values and compares bytes. The maximum-length vocabulary goes through the full independent gate. Checks proposed and verified tokens, chosen widths, prefix reuse and final token IDs. Dumps are excluded from timing. |
| `http` | Eight fresh server processes in A B B A / B A A B order. A is the normal release. B is the experimental binary. The [existing HTTP client](../../tests/bench_server.py) sends 50 requests per process. Requires identical request hashes, output and reasoning hashes, token counts, finish reasons and cached counts throughout. |
| [trace_rounds.py](trace_rounds.py) | Additional untimed replay with two temporary instrumented copies. Compares every raw output token, all seven proposed tokens per round, accepted counts and bonus IDs, and checks the responses against the normal HTTP run. Add `--experts` to audit the final expert selections and [replay the predictors](trace_experts.py). Use synthetic test inputs. The trace files include token IDs and, with the flag, expert IDs. |
| [same_host.py](same_host.py) | Extra A B B A comparison with both CPU executables built by the same experimental compiler. Reuses the exact CUDA library in a private directory. Compares every result against the normal HTTP test. |
| `cache` | Runs the [long prefix test](../../tests/test_prefix_cache.py) with uncached CUDA as the reference and cached Blood as the candidate. Includes edits, session switches, a wrapped ring, long generation, a non-streaming repeat and a bad request. |
| `prefill` | Synchronized time from prompt submission through the first prediction, with the drafter loaded. Eleven lengths, eight fresh processes, a warm-up sweep and two timed sweeps per process. Reports tokens divided by median elapsed time. |
| `decode` | Matched host loops over five prompts, with single-token ingestion, chunked ingestion followed by target-only decoding, fixed DFlash2 or adaptive DFlash2. A separate six-request sequence exercises reuse. A B B A order, one warm-up and three measured rounds per process. |

Pass `--json` to [summarize.py](summarize.py) for individual request statistics and per-kernel medians. The expert replay has [CPU-only tests](test_trace_experts.py) for malformed records and prediction order. Run `python3 -B experiments/nvptx/test_trace_experts.py` from the repository root.

Each build prints the directory containing the staged Blood source, device LLVM IR, PTX and assembler logs. The build fails if the device IR contains inline assembly or the candidate links the release CUDA library. The static dependency list cannot show libraries opened at runtime.

## Where the work happens

| Area | Source |
| --- | --- |
| Package assembly | [prepare.py](host/prepare.py) and [server.py](host/server.py) reuse the checkout's tokenizer, HTTP parser, cache policy, visit plan and checkpoint layout. They stage the selected entry point in a new directory. Changes to the release's function boundaries may require an adapter update. |
| Device memory and graphs | [memory](host/memory.blood), [dispatch](host/dispatch.blood), [speculative graphs](host/spec_native.blood), [sampled replay](host/round.blood) and [checkpoint storage](host/cache_dispatch.blood) |
| Decode | [attention](gpu/attention.blood), [dense layers](gpu/dense.blood), [routing](gpu/router.blood), [experts](gpu/moe.blood), [vocabulary head](gpu/head.blood) and [sampling](gpu/sample.blood) |
| Prompt processing | [attention](gpu/prefill_attention.blood), [projections](gpu/prefill_dense.blood), [message gates](gpu/prefill_gate.blood), [grouped experts](gpu/prefill_moe.blood) and [prefix checkpoints](gpu/prefix.blood) |
| Drafting | [DFlash2 layers](gpu/draft.blood), [window attention](gpu/window.blood), [candidate selection](gpu/pick.blood) and [draft dispatch](host/draft_dispatch.blood) |
| Verification only | [C++ harness](verify/measure.cpp), [CUDA controls](verify/tiled.cu) and [diagnostic Blood kernels](verify/checks.blood). The server build excludes this directory. |

The CUDA server chooses adaptive verification branches inside a conditional GPU graph. The Blood server reads the chosen width and launches one of eight captured graphs. The cost of that extra host round trip is included in the measurements. Both paths preserve the seven proposals if a sampled verification must replay at full width.
