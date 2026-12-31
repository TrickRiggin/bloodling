# Launch measurements, December 30, 2026

These tables come from the [original README at `6011bea`](https://github.com/TrickRiggin/bloodling/tree/6011bea986ad313fc6616af18a0fa2d9f4b396da).
They explain the original banner and preserve the other engines' comparison numbers.
Some entries used different checkpoints, formats or measurement dates.
Only Bloodling was retested in the [December 31 paired comparison](benchmarks.md).

## Prompt processing

The launch used an RTX 5090. The llama.cpp run used build `b13810`, the 16.41 GiB ggml-org NVFP4 GGUF and `-ngl 99 -fa 1`.
Bloodling had a 65,536-token context and 1,024- and 512-token prefill graphs.

| Prompt Length | Stock `llama.cpp` `b13810` CUDA | **Bloodling Plain FP8 (64K ctx)** | **Bloodling + DFlash2 (Full Server, 64K ctx)** | Plain vs `llama.cpp` | Full Server vs `llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`pp64`** | `2,019 ± 905 tok/s` | **`1,945` avg (`2,083` best)** | **`1,925` avg (`1,940` best)** | parity (`30.7 ms`) | parity (`33.0 ms`) |
| **`pp512`** | `8,317 ± 194 tok/s` | **`7,977` avg (`8,101` best)** | **`7,212` avg (`7,320` best)** | `-4.1%` (`63.2 ms`) | `-13.3%` (`69.9 ms`) |
| **`pp1024`** | `7,742 ± 261 tok/s` | **`9,529` avg (`9,614` best)** | **`8,405` avg (`8,589` best)** | **`+23.1%` faster** | **`+8.6%` faster** |
| **`pp2048`** | `6,691 ± 61 tok/s` | **`9,192` avg (`9,197` best)** | **`8,189` avg (`8,216` best)** | **`+37.4%` faster** | **`+22.4%` faster** |
| **`pp8192`** | `6,231 ± 259 tok/s` | **`8,487` avg (`8,529` best)** | **`8,244` avg (`8,253` best)** | **`+36.2%` faster** | **`+32.3%` faster** |
| **`pp32768`** | `4,859 tok/s` (`6.74 s`) | **`6,976` avg (`6,985` best)** (`4.69 s`) | **`6,927` avg (`6,928` best)** (`4.73 s`) | **`+43.6%` faster** | **`+42.6%` faster** |

## Generation

The greedy comparison used four 512-token requests. The December 3 entries
were earlier references. The ingine row also used an abliterated checkpoint.

| Engine (same RTX 5090) | Quant / Draft | `chat-trench` | `chat-cooling` | `code-parser` | `code-ring` | **4-Prompt Aggregate** | vs Stock GGUF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock `llama.cpp` `b13810`** (CUDA 13.5) | `ggml-org` NVFP4 GGUF (`16.41 GiB`), plain | `181.0` | `180.8` | `181.2` | `181.2` | **`181.1 tok/s`** (`tg512: 185.7`) | `1.00×` |
| **Bloodling Plain `M=1`** (Blood + CUDA MMA) | Native NVFP4/MXFP8 + FP8 dense, no draft | `180.4` | `181.0` | `179.7` | `179.8` | **`180.2 tok/s`** (`32–256t: 187–197`) | `1.00×` |
| **TensorFold v3.5 + DFlash2** (Dec 3 ref) | NVFP4 + DFlash2 | `184.1` | `180.2` | `215.1` | `223.6` | **`199.4 tok/s`** | `1.10×` |
| **Bloodling MMA + DFlash2** (Live HTTP/SSE) | Native NVFP4/MXFP8 + FP8 + DFlash2 B=8 (`T=0`) | **`234.5`** | **`239.2`** | **`319.7`** | **`335.2`** | **`275.4 tok/s`** (`sampled_512`: **`214.7`**) | **`1.52×`** (`+38%` vs TF v3.5) |
| **`ingine`** (C++20/CUDA, Dec 3 ref) | Abliterated ckpt + C++20/CUDA spec | `381.3` | `386.9` | `562.7` | `577.3` | **`462.0 tok/s`** | `2.55×` |

The highest recorded launch result on the 256-token GSM8K test was 475.7 tokens/s with 5.12 tokens per step.
Across nine decode benchmarks, 3,113 compared IDs matched, including the prompt predictions. The isolated
graph timings were 5.09 ms per plain step, 7.40 ms per eight-row verification and 106.5 ms per 1,024 prompt tokens.

See the [launch architecture notes](https://github.com/TrickRiggin/bloodling/blob/6011bea986ad313fc6616af18a0fa2d9f4b396da/notes/ARCHITECTURE.md)
for the original probes and design tradeoffs.
