# RTX 5090 measurements, December 31, 2026

The same 50 requests took **79.80 seconds per pass on the launch build and 43.17 seconds after tuning** on a single RTX 5090. That is 45.9% less total request time for this particular mix. It includes 24 requests designed to exercise document reuse. Each pass generated 12,255 tokens.

## What was held constant

- One 32 GB RTX 5090, Ubuntu 24.04 under WSL2, driver 621.01, CUDA 13.4.92 targeting `sm_120a` and Blood 0.0.26. The GPU also drove a desktop. Its clocks and available memory varied.
- Original Inkling 2 Mini and DFlash2 checkpoints. FP8 dense, native NVFP4/MXFP8 routed weights, batch one, 65,536-token context. Target and drafter weights occupied 17,557 MiB together. The launch server reported 3,464–3,472 MiB free after graph setup. The new server reported 2,855–2,857 MiB free on the same desktop.
- A is [the launch build](https://github.com/TrickRiggin/bloodling/tree/6011bea986ad313fc6616af18a0fa2d9f4b396da). B is the updated build. The order was A, B, B, A with a fresh process and a warm-up request per pass. Cold prompts had no shared token state. Process startup is excluded.
- One loopback HTTP client streamed responses and timed the first nonempty content or reasoning delta. Each profile reports the median time to first output (TTFT) and pooled post-first throughput. Throughput divides the sum of reported completion counts less one per request by total time between first and last nonempty deltas. Request wall time includes the terminal stream event.
- The benchmark rejected differences in request and response SHA-256 digests, prompt length, generated count, reasoning count and finish reason. The response digest covers both text channels, independent of how they were split into SSE events. **All 50 cases matched in all four passes**. These checks measure reproducibility on the fixtures. They do not rate answer quality.

## Generation

| Profile | A1 | B1 | B2 | A2 | A pooled | B pooled | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 257.9 | 371.1 | 353.3 | 266.9 | 262.3 | 362.0 | +38.0% |
| Sampled | 192.9 | 322.7 | 331.8 | 201.3 | 197.0 | 327.1 | +66.0% |
| Reasoning off | 220.2 | 331.9 | 351.4 | 245.6 | 232.2 | 341.4 | +47.0% |
| Mixed tasks | 295.4 | 419.4 | 431.0 | 297.2 | 296.3 | 425.1 | +43.5% |
| 8,246-token context | 159.9 | 271.6 | 286.5 | 164.5 | 162.2 | 278.8 | +72.0% |
| 32,822-token context | 122.4 | 240.0 | 239.2 | 124.5 | 123.4 | 239.6 | +94.1% |

All rates are tokens/s. Each of the first three profiles has four requests. Greedy uses temperature zero. Sampled uses temperature 0.7, top-p 0.95 and seed 1234. Reasoning off uses the greedy prompts with `reasoning_effort=none`. The mixed suite uses 12 separate tasks including email, math, code, Spanish and field reports. The long-context profiles each contain one handoff request per pass and use separate cache keys.

| Profile | Generated per pass | Reasoning per pass | A TTFT, ms | B TTFT, ms | Change | A wall, s/pass | B wall, s/pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 2,048 | 2,040 | 50.34 | 34.24 | -32.0% | 8.00 | 5.78 |
| Sampled | 2,048 | 2,040 | 58.48 | 34.03 | -41.8% | 10.61 | 6.38 |
| Reasoning off | 1,851 | 0 | 40.66 | 24.94 | -38.7% | 8.14 | 5.52 |
| Mixed tasks | 5,308 | 2,040 | 48.24 | 28.14 | -41.7% | 19.11 | 13.32 |
| 8,246-token context | 512 | 0 | 903.66 | 719.69 | -20.4% | 4.05 | 2.55 |
| 32,822-token context | 320 | 0 | 4,236.84 | 3,128.25 | -26.2% | 6.82 | 4.46 |

The reasoning-on prompts used almost their entire 512-token budget for reasoning. For visible answers, the reasoning-off and mixed suites are more informative. A 512-token budget is an upper bound. A stop before the limit contributes only the actual tokens and elapsed time.

## Prompt processing

These are synchronized `prefill` CLI measurements including DFlash2 context projection and the final target prediction. Each length uses deterministic token IDs, a reset state and no cross-request reuse. The benchmark takes five repetitions through 512 tokens, three through 2,048 and two thereafter per pass. The rates below use mean elapsed time across both passes, excluding reset time. Every reported top prediction matched at each length.

| Tokens | A1 ms | B1 ms | B2 ms | A2 ms | A tokens/s | B tokens/s | Change | Top ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 31.51 | 20.67 | 20.57 | 31.61 | 2,028 | 3,104 | +53.1% | 293 |
| 128 | 37.26 | 25.18 | 24.93 | 37.19 | 3,439 | 5,109 | +48.6% | 149 |
| 512 | 67.94 | 53.22 | 53.43 | 69.85 | 7,432 | 9,601 | +29.2% | 19907 |
| 1,024 | 118.01 | 91.99 | 91.46 | 112.47 | 8,886 | 11,164 | +25.6% | 64 |
| 2,048 | 235.87 | 191.05 | 189.53 | 234.66 | 8,705 | 10,763 | +23.6% | 171 |
| 8,192 | 949.36 | 787.86 | 785.59 | 952.67 | 8,614 | 10,413 | +20.9% | 82 |
| 32,768 | 4,568.24 | 3,517.93 | 3,499.47 | 4,493.39 | 7,232 | 9,339 | +29.1% | 20276 |
| 65,536 | 11,530.69 | 7,935.28 | 7,660.30 | 11,103.12 | 5,791 | 8,404 | +45.1% | 25832 |

## Drafting and verification

The `spec` CLI times a fixed seven proposals plus one anchor. It compares 256 generated tokens and the prompt prediction with sequential target evaluation. This isolates the cost of the drafter and verifier from the server's adaptive scheduling. The same 257 IDs matched across both builds at each length.

| Prompt tokens | Measurement | A | B | Change |
| --- | --- | ---: | ---: | ---: |
| 30 | Sequential target, tokens/s | 183.418 | 228.248 | +24.4% |
| 30 | Fixed-width speculative, tokens/s | 284.930 | 344.711 | +21.0% |
| 30 | Drafter, ms/round | 1.222 | 0.898 | -26.5% |
| 30 | Verifier, ms/round | 9.657 | 8.089 | -16.2% |
| 30 | Commit, ms/round | 0.077 | 0.069 | -10.1% |
| 30 | Tokens per round | 3.134 | 3.134 | +0.0% |
| 2,078 | Sequential target, tokens/s | 114.631 | 182.935 | +59.6% |
| 2,078 | Fixed-width speculative, tokens/s | 237.762 | 349.768 | +47.1% |
| 2,078 | Drafter, ms/round | 3.156 | 1.246 | -60.5% |
| 2,078 | Verifier, ms/round | 13.077 | 9.761 | -25.4% |
| 2,078 | Commit, ms/round | 0.078 | 0.082 | +4.2% |
| 2,078 | Tokens per round | 3.879 | 3.879 | +0.0% |

On the longer probe the commit step took about 0.003 ms more per round, while drafting and verification together saved over 5 ms. The server can verify fewer rows when the drafter is uncertain. This can lower accepted tokens per round while increasing tokens per second. Sampled blocks that outgrow a short verification replay at full width with the original seed. No tentative token is sent to the client.

### What the adaptive server actually verified

An untimed trace on 20 requests compared the generated token IDs from the launch binary, the adaptive server and the fallback with the GPU switch disabled. All 7,331 IDs matched. The eight additional sampling tests varied temperature from 0.05 to 1.45 and top-p from 0.01 to 1.0. Verification totals include the full cost of replaying partially checked blocks. The first token of each request comes from prefill.

| Profile | Output IDs | Rounds A | Rounds B | Target rows A | Target rows B | Replays B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 2,048 | 680 | 750 | 5,440 | 3,012 | 0 |
| Sampled | 2,048 | 738 | 738 | 5,904 | 3,413 | 57 |
| Reasoning off | 1,851 | 673 | 708 | 5,384 | 2,935 | 0 |
| Extra sampling settings | 1,384 | 528 | 528 | 4,224 | 2,427 | 38 |

For example, the greedy run took 70 extra rounds but processed 44.6% fewer target rows. The seeded run kept exactly the same 738 final blocks.

## Prompt cache and first output

The first three workloads repeat a field log, append a follow-up turn, then edit the question. The next two keep long system instructions while changing the final user document. All fixtures require the same ticket code in the answer. The table reports TTFT from the HTTP client, including tokenization, prefill and the first visible delta.

| Case | Prompt tokens | B reused | A ms | B ms | B vs A |
| --- | ---: | ---: | ---: | ---: | ---: |
| short-cold | 479 | 0 | 74.28 | 58.92 | -20.7% |
| short-repeat | 479 | 479 | 75.16 | 0.53 | -99.3% |
| short-append | 502 | 448 | 77.24 | 27.44 | -64.5% |
| short-edit | 479 | 448 | 75.43 | 25.82 | -65.8% |
| medium-cold | 3,658 | 0 | 487.09 | 393.97 | -19.1% |
| medium-repeat | 3,658 | 3,658 | 486.58 | 0.81 | -99.8% |
| medium-append | 3,681 | 3,648 | 481.78 | 31.06 | -93.6% |
| medium-edit | 3,658 | 3,648 | 489.02 | 25.93 | -94.7% |
| long-cold | 13,977 | 0 | 1,770.89 | 1,433.81 | -19.0% |
| long-repeat | 13,977 | 13,977 | 1,772.82 | 1.15 | -99.9% |
| long-append | 14,000 | 13,952 | 1,788.65 | 37.24 | -97.9% |
| long-edit | 13,977 | 13,952 | 1,779.66 | 36.46 | -98.0% |
| doc-3465-one | 4,398 | 0 | 494.60 | 410.10 | -17.1% |
| doc-3465-two | 4,497 | 3,456 | 509.33 | 121.62 | -76.1% |
| doc-3465-three | 5,105 | 3,456 | 579.08 | 178.60 | -69.2% |
| doc-3465-four | 3,678 | 3,456 | 443.88 | 64.40 | -85.5% |
| doc-3465-again | 4,492 | 3,456 | 509.43 | 118.22 | -76.8% |
| doc-3465-repeat | 4,492 | 4,492 | 509.99 | 0.83 | -99.8% |
| doc-13655-one | 14,588 | 0 | 1,621.52 | 1,274.98 | -21.4% |
| doc-13655-two | 14,687 | 13,632 | 1,665.12 | 128.46 | -92.3% |
| doc-13655-three | 15,295 | 13,632 | 1,761.37 | 186.62 | -89.4% |
| doc-13655-four | 13,868 | 13,632 | 1,620.22 | 73.34 | -95.5% |
| doc-13655-again | 14,682 | 13,696 | 1,696.71 | 121.68 | -92.8% |
| doc-13655-repeat | 14,682 | 14,682 | 1,696.42 | 0.82 | -100.0% |

## Individual generation requests

Rates are pooled across the two runs of each build. All rows below were cold. The context fixtures use 8,192 and 32,768 filler tokens plus the question and chat template.

| Profile | Case | Prompt | Output | Reasoning | A tokens/s | B tokens/s | A TTFT ms | B TTFT ms | Finish |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | chat-trench | 58 | 512 | 510 | 255.0 | 359.4 | 50.91 | 34.49 | length |
| Greedy | chat-cooling | 50 | 512 | 510 | 221.9 | 313.1 | 49.08 | 33.34 | length |
| Greedy | code-parser | 73 | 512 | 510 | 287.4 | 392.7 | 51.35 | 34.88 | length |
| Greedy | code-ring | 74 | 512 | 510 | 299.2 | 395.7 | 51.87 | 35.18 | length |
| Sampled | chat-trench | 58 | 512 | 510 | 168.2 | 283.6 | 58.06 | 34.24 | length |
| Sampled | chat-cooling | 50 | 512 | 510 | 167.2 | 271.8 | 56.40 | 32.88 | length |
| Sampled | code-parser | 73 | 512 | 510 | 247.6 | 407.8 | 59.77 | 34.58 | length |
| Sampled | code-ring | 74 | 512 | 510 | 230.5 | 389.2 | 60.35 | 34.87 | length |
| Reasoning off | chat-trench | 58 | 499 | 0 | 215.4 | 327.4 | 40.56 | 24.29 | stop |
| Reasoning off | chat-cooling | 50 | 455 | 0 | 229.5 | 348.2 | 42.87 | 23.85 | stop |
| Reasoning off | code-parser | 73 | 417 | 0 | 254.9 | 368.9 | 45.05 | 25.44 | stop |
| Reasoning off | code-ring | 74 | 480 | 0 | 235.8 | 328.6 | 41.85 | 28.71 | stop |
| 8,246-token context | handoff | 8246 | 512 | 0 | 162.2 | 278.8 | 903.66 | 719.69 | length |
| 32,822-token context | handoff | 32822 | 320 | 0 | 123.4 | 239.6 | 4,236.84 | 3,128.25 | stop |
| Mixed tasks | email | 50 | 107 | 0 | 297.6 | 392.8 | 39.24 | 23.35 | stop |
| Mixed tasks | math | 64 | 512 | 510 | 356.6 | 484.3 | 51.22 | 31.70 | length |
| Mixed tasks | story | 53 | 512 | 0 | 202.7 | 303.4 | 39.48 | 23.09 | length |
| Mixed tasks | python | 59 | 512 | 510 | 371.7 | 507.7 | 52.32 | 33.01 | length |
| Mixed tasks | copy | 715 | 512 | 0 | 560.4 | 746.5 | 140.17 | 92.15 | length |
| Mixed tasks | sql | 59 | 512 | 0 | 435.6 | 558.0 | 45.09 | 24.78 | length |
| Mixed tasks | list | 40 | 512 | 0 | 706.7 | 913.6 | 37.15 | 21.98 | length |
| Mixed tasks | explain | 53 | 512 | 510 | 233.8 | 344.0 | 51.63 | 31.68 | length |
| Mixed tasks | longedit | 4844 | 317 | 0 | 177.7 | 310.4 | 646.84 | 495.35 | stop |
| Mixed tasks | multilingual | 51 | 459 | 0 | 210.7 | 312.5 | 39.98 | 23.36 | stop |
| Mixed tasks | json | 54 | 512 | 510 | 270.3 | 380.9 | 48.24 | 33.46 | length |
| Mixed tasks | design | 51 | 329 | 0 | 242.3 | 337.6 | 38.32 | 23.55 | stop |

## Release checks

- Blood type checking, release build and three VM tests passed. The CUDA 13.4 compiler emitted 95 device kernels with zero reported register spill loads or stores.
- 124 CUDA checks passed, including 99 deliberate fault controls. The independent reference tests use operation-specific floating-point tolerances. The direct binary comparisons below used exact equality.
- The launch and tuned builds returned identical 200,058-element FP32 vectors before sampling for 70 FP8 prompts and 60 BF16 prompts. Separate full-response checks passed for 70 FP8 cold/warm pairs against launch and 60 BF16 pairs with the cache off and on.
- Both golden runs produced all 33 expected IDs. The eight-row verifier matched sequential evaluation. A separate sweep without the drafter matched the launch build’s first prediction for 22 lengths from one through 8,192 tokens. The server tokenizer matched the 11 reference cases. The live tests covered SSE, non-streaming JSON, usage, stop sequences, multi-turn requests and sampling. Running the README example twice returned 0 then 24 reused tokens with caching on and 0 then 0 with caching off. All four answers were identical.
- In diagnostic runs, 1,872 sampler cases and 132 routed expert cases matched the launch build. The 65,001-token edited request reused 64,960 tokens and returned the same output as a cold run. A separate 2,304-token generation exercised a full ring wrap.

## Tuning decisions

- The GPU chooses a verification width from one through eight. A fixed small block saves work on uncertain text but cuts long accepted runs short. A fixed large block spends work on rows that often go unused.
- Sharing routing work across the two expert projections helped short prompts. Larger 96- and 128-token expert tiles helped a few concentrated routes and lost on mixed inputs. The release uses 32 or 64.
- Narrow full-attention blocks benefited from reading eight keys ahead. Wider blocks benefited from keeping more warps resident. The release uses a shallower pipeline for those blocks.
- A trial that skipped the drafter during a sampled replay returned identical IDs but lost about 2.6% in both timing orders. The release keeps the simpler full replay.

## Reproduce the comparison

Build both revisions in separate directories using the [build instructions](../README.md#build-and-run). Stop any existing model server before benchmarking. Set `OLD` to the absolute path of the launch checkout containing its release binary and CUDA library. Run the following from the updated checkout. The HTTP benchmark uses the Python standard library.

```bash
export INKLING_MODEL_DIR=/path/to/Inkling-2-Mini
export INKLING_DFLASH_DIR=/path/to/Inkling-2-Mini-DFlash2
export INKLING_GOLDEN_JSON=/path/to/orig_kv16_chat.json
export OLD=/path/to/bloodling-6011bea
export LD_LIBRARY_PATH="$PWD/cuda/build:$LD_LIBRARY_PATH"
results=$(mktemp -d)
lanes=greedy,sampled,direct,prefix,documents,context-8192,context-32768,mixed
for tag in 1A 2B 3B 4A; do
    root="$PWD"
    case "$tag" in *A) root="$OLD" ;; esac
    python3 tests/bench_server.py --root "$root" --ctx 65536 --tokens 512 --lanes "$lanes" \
      > "$results/$tag.jsonl" 2> "$results/$tag.log" || exit 1
done
python3 tests/compare_runs.py "$results"/{1A,2B,3B,4A}.jsonl
```

For the CLI sweeps use Bash and the same environment. The second prompt prepends 2,048 deterministic IDs to the 30-token golden prompt.

```bash
for tag in 1A 2B 3B 4A; do
    root="$PWD"
    case "$tag" in *A) root="$OLD" ;; esac
    LD_LIBRARY_PATH="$root/cuda/build:$LD_LIBRARY_PATH" "$root/bloodling_bin" prefill \
      "$INKLING_MODEL_DIR" 64,128,512,1024,2048,8192,32768,65536 fp8 65536 "$INKLING_DFLASH_DIR" \
      > "$results/prefill-$tag.log" || exit 1
done
for repeats in 0 512; do
    ids=$(python3 -c 'import json,os,sys; p=json.load(open(os.environ["INKLING_GOLDEN_JSON"]))["prompt_ids"];print(",".join(map(str,[123,645,1995,5000]*int(sys.argv[1])+p)))' "$repeats")
    for tag in 1A 2B 3B 4A; do
        root="$PWD"
        case "$tag" in *A) root="$OLD" ;; esac
        LD_LIBRARY_PATH="$root/cuda/build:$LD_LIBRARY_PATH" "$root/bloodling_bin" spec \
          "$INKLING_MODEL_DIR" "$INKLING_DFLASH_DIR" "$ids" 256 fp8 1 0 \
          > "$results/spec-$repeats-$tag.log" || exit 1
    done
done
```

The CUDA and server suites need NumPy. Tokenizer parity also needs Transformers and the target tokenizer. The external PyTorch reference JSON must contain `prompt_ids`, the 33 `greedy_tokens` including the prompt prediction, and the prefill top IDs and logits. The weights and golden file are supplied separately.

```bash
blood test --engine vm
python3 tests/test_kernels.py
python3 tests/verify_golden.py fp8
python3 tests/verify_golden.py fp8 --spec
python3 tests/test_server.py
python3 tests/test_prefix_cache.py --long --reference-root "$OLD"
python3 tests/test_prefix_cache.py --dtype bf16
```

The prefix suite uses dedicated loopback servers. Omitting `--reference-root` compares the current server with and without caching. The longer test checks 65,001-token input, sliding-window wraparound and generation past the 2,048-row ring.

See the [implementation details](ARCHITECTURE.md) and [launch comparisons](launch-benchmarks.md).
