# Scheduling 87 Blood kernels on the RTX 5090

**The tuned server took 2.1% less time than the previous Blood server and 6.7% less than Bloodling’s CUDA release.** Each pass served 50 requests and produced the same 12,255 tokens. This is one model on one card. The results compare these specific implementations, including their kernel layouts and graph dispatch.

| Setup | Measured configuration |
| --- | --- |
| Hardware | One 32 GB RTX 5090, driver 621.01, Ubuntu 24.04 under WSL2 |
| Model | Inkling 2 Mini with DFlash2, FP8 dense layers, native NVFP4 and MXFP8 experts |
| Serving | One client on loopback, 65,536-token context, 1,024-token prompt chunks, previous-prompt cache, adaptive verification |
| Builds | [Previous Blood](https://github.com/TrickRiggin/bloodling/tree/766bae5ad15b85ee71515ea6d803519c52a8dd9a), [unchanged CUDA release](https://github.com/TrickRiggin/bloodling/tree/d1ba1e0bd685222bf896cb4d97f510b86de09d89), [tuned Blood](README.md) |

## Response times

| Control | Control, s | Tuned Blood, s | Time saved | Faster cases |
| --- | ---: | ---: | ---: | ---: |
| Previous Blood (86 kernels) | 39.53 | 38.71 | 2.1% | 50 of 50 |
| Release CUDA C++ | 41.54 | 38.76 | 6.7% | 50 of 50 |

We reran both controls on December 31, 2026 (Pacific). Each comparison used eight fresh processes in A B B A / B A A B order. A was the control and B was the tuned server. The two tuned columns below come from separate runs. The [previously published timings](results.md) are separate measurements.

For each process we excluded model loading and one warm-up, then summed all 50 client durations through the final streaming event. The table shows the mean across four processes per build. Faster cases count requests with lower mean total time. A pass included 234,915 prompt tokens with 141,800 reused, and 6,120 of the 12,255 generated tokens went to reasoning. Even the slowest tuned pass beat the fastest control in both comparisons.

**First output** is the median time to the first nonempty text or reasoning event. Lower is better. **Decode** is the sum of generated tokens after the first token per request divided by total decode seconds. Higher is better. The greedy and sampled workloads each spent 2,040 of 2,048 tokens on reasoning.

| Workload | Unit | Previous | Tuned vs previous | Change | CUDA | Tuned vs CUDA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 13,977-token document, cold | ms | 1,330.42 | 1,257.89 | -5.5% | 1,384.80 | 1,258.50 |
| Edited question, 13,952 tokens reused | ms | 29.67 | 29.43 | -0.8% | 34.69 | 29.35 |
| Exact repeat, 13,977 tokens reused | ms | 0.77 | 0.77 | +0.7% | 1.03 | 0.76 |
| 4,844-token editing task, cold | ms | 462.77 | 435.00 | -6.0% | 481.13 | 435.18 |
| Greedy | tok/s | 393.8 | 400.2 | +1.6% | 377.1 | 399.8 |
| Seeded top-p | tok/s | 364.9 | 371.9 | +1.9% | 341.7 | 371.4 |
| Reasoning off | tok/s | 374.4 | 380.9 | +1.7% | 358.9 | 380.4 |
| Twelve mixed tasks | tok/s | 457.3 | 466.5 | +2.0% | 439.6 | 465.8 |
| 8,246-token context | tok/s | 312.3 | 317.0 | +1.5% | 293.3 | 316.6 |
| 32,822-token context | tok/s | 259.4 | 263.9 | +1.8% | 244.8 | 263.7 |

The change column compares tuned Blood to previous Blood using unrounded times and rates. The cache policy, cache hits, sampling settings and number of accepted proposals stayed the same. Millisecond-scale repeats are sensitive to client scheduling. Four timings per case cannot establish a reliable difference that small.

**Host compiler control.** With [both CPU programs compiled by the experimental compiler](same_host.py), the unchanged CUDA library took 41.57 s and Blood took 38.71 s per pass in a separate A B B A run. This holds the host compiler constant. The dispatch paths still differ. CUDA uses a conditional graph. Blood reads the chosen width and launches one of eight captured graphs.

The detailed tables show first output and mean total time in milliseconds. We omit decode rates for prefix and retrieval tests because some answers fit in one streaming event.

<details>
<summary>All four pairs and eight workloads against Previous Blood</summary>

| Pair | Ran first | Previous Blood, s | Tuned, s | Time change |
| ---: | --- | ---: | ---: | ---: |
| 1 | Previous Blood | 39.5222 | 38.6674 | -2.2% |
| 2 | Tuned | 39.5343 | 38.7639 | -1.9% |
| 3 | Tuned | 39.5308 | 38.6739 | -2.2% |
| 4 | Previous Blood | 39.5351 | 38.7541 | -2.0% |
| **Mean** |  | **39.5306** | **38.7148** | **-2.1%** |

| Workload | Cases | Previous Blood tok/s | Tuned tok/s | Previous Blood first | Tuned first | Previous Blood total | Tuned total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 4 | 393.8 | 400.2 | 30.89 | 30.71 | 1,328.39 | 1,307.62 |
| Sampled | 4 | 364.9 | 371.9 | 30.63 | 30.68 | 1,430.80 | 1,404.45 |
| Reasoning off | 4 | 374.4 | 380.9 | 21.88 | 21.88 | 1,257.30 | 1,236.07 |
| Prefix edits and repeats | 12 |  |  | 24.02 | 23.92 | 178.38 | 169.40 |
| 8,246-token handoff | 1 | 312.3 | 317.0 | 648.78 | 640.99 | 2,285.10 | 2,253.18 |
| 32,822-token handoff | 1 | 259.4 | 263.9 | 2,801.53 | 2,782.08 | 4,030.99 | 3,990.77 |
| Document questions | 12 |  |  | 118.41 | 109.31 | 219.81 | 211.62 |
| Mixed tasks | 12 | 457.3 | 466.5 | 25.42 | 25.00 | 1,030.85 | 1,008.84 |

</details>

<details>
<summary>All 50 requests against Previous Blood (50 lower mean completion times)</summary>

| # | Request | Prompt | Reused | Output | Previous Blood first | Tuned first | Previous Blood total | Tuned total | Total change |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | greedy / chat-trench | 58 | 0 | 512 | 30.70 | 30.50 | 1,335.94 | 1,315.54 | -1.5% |
| 2 | greedy / chat-cooling | 50 | 0 | 512 | 29.65 | 29.46 | 1,522.74 | 1,499.43 | -1.5% |
| 3 | greedy / code-parser | 73 | 0 | 512 | 31.74 | 31.63 | 1,234.52 | 1,217.49 | -1.4% |
| 4 | greedy / code-ring | 74 | 0 | 512 | 31.13 | 30.94 | 1,220.36 | 1,198.02 | -1.8% |
| 5 | sampled / chat-trench | 58 | 0 | 512 | 30.27 | 30.11 | 1,616.85 | 1,589.90 | -1.7% |
| 6 | sampled / chat-cooling | 50 | 0 | 512 | 29.01 | 28.68 | 1,717.68 | 1,686.26 | -1.8% |
| 7 | sampled / code-parser | 73 | 0 | 512 | 31.02 | 30.80 | 1,170.53 | 1,146.75 | -2.0% |
| 8 | sampled / code-ring | 74 | 0 | 512 | 31.27 | 31.19 | 1,218.12 | 1,194.89 | -1.9% |
| 9 | direct / chat-trench | 58 | 0 | 499 | 21.32 | 21.38 | 1,417.60 | 1,394.78 | -1.6% |
| 10 | direct / chat-cooling | 50 | 0 | 455 | 20.54 | 20.42 | 1,209.63 | 1,189.61 | -1.7% |
| 11 | direct / code-parser | 73 | 0 | 417 | 22.47 | 22.43 | 1,051.42 | 1,032.36 | -1.8% |
| 12 | direct / code-ring | 74 | 0 | 480 | 23.06 | 23.07 | 1,350.57 | 1,327.54 | -1.7% |
| 13 | prefix / short-cold | 479 | 0 | 7 | 59.66 | 52.21 | 68.80 | 61.07 | -11.2% |
| 14 | prefix / short-repeat | 479 | 479 | 7 | 0.56 | 0.54 | 9.70 | 9.43 | -2.8% |
| 15 | prefix / short-append | 502 | 448 | 7 | 23.16 | 23.22 | 32.12 | 31.94 | -0.6% |
| 16 | prefix / short-edit | 479 | 448 | 7 | 21.50 | 21.57 | 30.34 | 30.19 | -0.5% |
| 17 | prefix / medium-cold | 3,658 | 0 | 7 | 360.53 | 337.53 | 387.77 | 364.66 | -6.0% |
| 18 | prefix / medium-repeat | 3,658 | 3,658 | 7 | 0.71 | 0.72 | 28.26 | 27.77 | -1.7% |
| 19 | prefix / medium-append | 3,681 | 3,648 | 7 | 24.70 | 24.57 | 34.69 | 34.49 | -0.6% |
| 20 | prefix / medium-edit | 3,658 | 3,648 | 7 | 20.21 | 20.08 | 58.34 | 57.55 | -1.4% |
| 21 | prefix / long-cold | 13,977 | 0 | 7 | 1,330.42 | 1,257.89 | 1,358.45 | 1,286.25 | -5.3% |
| 22 | prefix / long-repeat | 13,977 | 13,977 | 7 | 0.77 | 0.77 | 30.09 | 29.31 | -2.6% |
| 23 | prefix / long-append | 14,000 | 13,952 | 7 | 31.18 | 30.98 | 42.64 | 41.99 | -1.5% |
| 24 | prefix / long-edit | 13,977 | 13,952 | 7 | 29.67 | 29.43 | 59.33 | 58.19 | -1.9% |
| 25 | context-8192 / handoff | 8,246 | 0 | 512 | 648.78 | 640.99 | 2,285.10 | 2,253.18 | -1.4% |
| 26 | context-32768 / handoff | 32,822 | 0 | 320 | 2,801.53 | 2,782.08 | 4,030.99 | 3,990.77 | -1.0% |
| 27 | documents / doc-3465-one | 4,398 | 0 | 7 | 381.80 | 364.40 | 391.84 | 374.35 | -4.5% |
| 28 | documents / doc-3465-two | 4,497 | 3,456 | 7 | 118.36 | 108.22 | 128.46 | 118.13 | -8.0% |
| 29 | documents / doc-3465-three | 5,105 | 3,456 | 7 | 170.43 | 159.51 | 180.81 | 169.55 | -6.2% |
| 30 | documents / doc-3465-four | 3,678 | 3,456 | 7 | 55.79 | 55.64 | 66.52 | 65.53 | -1.5% |
| 31 | documents / doc-3465-again | 4,492 | 3,456 | 7 | 116.50 | 106.39 | 126.67 | 116.30 | -8.2% |
| 32 | documents / doc-3465-repeat | 4,492 | 4,492 | 7 | 0.72 | 0.73 | 10.90 | 10.60 | -2.7% |
| 33 | documents / doc-13655-one | 14,588 | 0 | 7 | 1,173.20 | 1,156.96 | 1,184.18 | 1,168.12 | -1.4% |
| 34 | documents / doc-13655-two | 14,687 | 13,632 | 7 | 125.56 | 115.75 | 137.17 | 126.84 | -7.5% |
| 35 | documents / doc-13655-three | 15,295 | 13,632 | 7 | 181.15 | 170.30 | 192.80 | 181.45 | -5.9% |
| 36 | documents / doc-13655-four | 13,868 | 13,632 | 7 | 64.70 | 64.29 | 76.30 | 75.35 | -1.2% |
| 37 | documents / doc-13655-again | 14,682 | 13,696 | 7 | 118.41 | 110.29 | 129.85 | 121.36 | -6.5% |
| 38 | documents / doc-13655-repeat | 14,682 | 14,682 | 7 | 0.80 | 0.76 | 12.28 | 11.81 | -3.8% |
| 39 | mixed / email | 50 | 0 | 107 | 20.34 | 20.24 | 276.93 | 271.27 | -2.0% |
| 40 | mixed / math | 64 | 0 | 512 | 28.88 | 28.59 | 1,009.60 | 988.60 | -2.1% |
| 41 | mixed / story | 53 | 0 | 512 | 20.27 | 20.28 | 1,559.35 | 1,533.87 | -1.6% |
| 42 | mixed / python | 59 | 0 | 512 | 29.41 | 29.16 | 955.85 | 936.28 | -2.0% |
| 43 | mixed / copy | 715 | 0 | 512 | 89.10 | 82.02 | 727.16 | 705.46 | -3.0% |
| 44 | mixed / sql | 59 | 0 | 512 | 21.37 | 21.36 | 873.36 | 854.70 | -2.1% |
| 45 | mixed / list | 40 | 0 | 512 | 18.39 | 18.40 | 551.85 | 534.85 | -3.1% |
| 46 | mixed / explain | 53 | 0 | 512 | 28.97 | 28.64 | 1,430.18 | 1,402.37 | -1.9% |
| 47 | mixed / longedit | 4,844 | 0 | 317 | 462.77 | 435.00 | 1,416.15 | 1,372.54 | -3.1% |
| 48 | mixed / multilingual | 51 | 0 | 459 | 20.21 | 20.03 | 1,388.06 | 1,363.07 | -1.8% |
| 49 | mixed / json | 54 | 0 | 512 | 29.15 | 28.80 | 1,272.24 | 1,249.59 | -1.8% |
| 50 | mixed / design | 51 | 0 | 329 | 20.09 | 20.06 | 909.53 | 893.47 | -1.8% |

</details>

<details>
<summary>All four pairs and eight workloads against CUDA</summary>

| Pair | Ran first | CUDA, s | Tuned, s | Time change |
| ---: | --- | ---: | ---: | ---: |
| 1 | CUDA | 41.5862 | 38.7638 | -6.8% |
| 2 | Tuned | 41.5803 | 38.7525 | -6.8% |
| 3 | Tuned | 41.5003 | 38.7585 | -6.6% |
| 4 | CUDA | 41.4931 | 38.7503 | -6.6% |
| **Mean** |  | **41.5400** | **38.7563** | **-6.7%** |

| Workload | Cases | CUDA tok/s | Tuned tok/s | CUDA first | Tuned first | CUDA total | Tuned total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 4 | 377.1 | 399.8 | 33.39 | 30.70 | 1,388.40 | 1,308.89 |
| Sampled | 4 | 341.7 | 371.4 | 33.19 | 30.40 | 1,528.41 | 1,405.89 |
| Reasoning off | 4 | 358.9 | 380.4 | 24.12 | 21.97 | 1,312.73 | 1,237.78 |
| Prefix edits and repeats | 12 |  |  | 28.09 | 23.88 | 187.17 | 169.50 |
| 8,246-token handoff | 1 | 293.3 | 316.6 | 695.30 | 640.66 | 2,437.47 | 2,254.94 |
| 32,822-token handoff | 1 | 244.8 | 263.7 | 2,988.96 | 2,782.24 | 4,292.39 | 3,992.07 |
| Document questions | 12 |  |  | 120.15 | 109.26 | 230.49 | 211.68 |
| Mixed tasks | 12 | 439.6 | 465.8 | 27.53 | 25.00 | 1,073.34 | 1,010.41 |

</details>

<details>
<summary>All 50 requests against CUDA (50 lower mean completion times)</summary>

| # | Request | Prompt | Reused | Output | CUDA first | Tuned first | CUDA total | Tuned total | Total change |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | greedy / chat-trench | 58 | 0 | 512 | 33.32 | 30.44 | 1,397.36 | 1,316.33 | -5.8% |
| 2 | greedy / chat-cooling | 50 | 0 | 512 | 32.26 | 29.49 | 1,603.02 | 1,504.29 | -6.2% |
| 3 | greedy / code-parser | 73 | 0 | 512 | 33.99 | 31.67 | 1,283.32 | 1,213.58 | -5.4% |
| 4 | greedy / code-ring | 74 | 0 | 512 | 33.41 | 30.97 | 1,269.89 | 1,201.37 | -5.4% |
| 5 | sampled / chat-trench | 58 | 0 | 512 | 33.01 | 30.05 | 1,740.21 | 1,592.42 | -8.5% |
| 6 | sampled / chat-cooling | 50 | 0 | 512 | 31.64 | 28.59 | 1,845.45 | 1,688.14 | -8.5% |
| 7 | sampled / code-parser | 73 | 0 | 512 | 33.35 | 30.75 | 1,235.61 | 1,146.86 | -7.2% |
| 8 | sampled / code-ring | 74 | 0 | 512 | 33.84 | 31.01 | 1,292.38 | 1,196.14 | -7.4% |
| 9 | direct / chat-trench | 58 | 0 | 499 | 23.77 | 21.42 | 1,482.80 | 1,396.05 | -5.9% |
| 10 | direct / chat-cooling | 50 | 0 | 455 | 22.87 | 20.39 | 1,264.50 | 1,191.58 | -5.8% |
| 11 | direct / code-parser | 73 | 0 | 417 | 24.41 | 22.45 | 1,092.71 | 1,033.93 | -5.4% |
| 12 | direct / code-ring | 74 | 0 | 480 | 25.13 | 23.06 | 1,410.89 | 1,329.55 | -5.8% |
| 13 | prefix / short-cold | 479 | 0 | 7 | 56.51 | 52.78 | 65.75 | 61.54 | -6.4% |
| 14 | prefix / short-repeat | 479 | 479 | 7 | 0.50 | 0.51 | 9.83 | 9.41 | -4.3% |
| 15 | prefix / short-append | 502 | 448 | 7 | 26.61 | 23.14 | 35.77 | 31.88 | -10.9% |
| 16 | prefix / short-edit | 479 | 448 | 7 | 25.15 | 21.41 | 34.12 | 30.02 | -12.0% |
| 17 | prefix / medium-cold | 3,658 | 0 | 7 | 375.21 | 337.56 | 404.16 | 364.69 | -9.8% |
| 18 | prefix / medium-repeat | 3,658 | 3,658 | 7 | 0.76 | 0.70 | 29.86 | 27.82 | -6.8% |
| 19 | prefix / medium-append | 3,681 | 3,648 | 7 | 29.38 | 24.58 | 39.90 | 34.41 | -13.8% |
| 20 | prefix / medium-edit | 3,658 | 3,648 | 7 | 25.66 | 20.08 | 65.98 | 57.42 | -13.0% |
| 21 | prefix / long-cold | 13,977 | 0 | 7 | 1,384.80 | 1,258.50 | 1,415.51 | 1,287.35 | -9.1% |
| 22 | prefix / long-repeat | 13,977 | 13,977 | 7 | 1.03 | 0.76 | 31.57 | 29.20 | -7.5% |
| 23 | prefix / long-append | 14,000 | 13,952 | 7 | 36.10 | 30.98 | 47.85 | 41.98 | -12.3% |
| 24 | prefix / long-edit | 13,977 | 13,952 | 7 | 34.69 | 29.35 | 65.68 | 58.26 | -11.3% |
| 25 | context-8192 / handoff | 8,246 | 0 | 512 | 695.30 | 640.66 | 2,437.47 | 2,254.94 | -7.5% |
| 26 | context-32768 / handoff | 32,822 | 0 | 320 | 2,988.96 | 2,782.24 | 4,292.39 | 3,992.07 | -7.0% |
| 27 | documents / doc-3465-one | 4,398 | 0 | 7 | 399.02 | 364.50 | 409.58 | 374.37 | -8.6% |
| 28 | documents / doc-3465-two | 4,497 | 3,456 | 7 | 119.83 | 108.13 | 130.47 | 118.06 | -9.5% |
| 29 | documents / doc-3465-three | 5,105 | 3,456 | 7 | 173.67 | 159.91 | 184.38 | 169.87 | -7.9% |
| 30 | documents / doc-3465-four | 3,678 | 3,456 | 7 | 62.93 | 55.55 | 73.58 | 65.45 | -11.0% |
| 31 | documents / doc-3465-again | 4,492 | 3,456 | 7 | 118.24 | 106.41 | 128.83 | 116.42 | -9.6% |
| 32 | documents / doc-3465-repeat | 4,492 | 4,492 | 7 | 0.68 | 0.71 | 11.32 | 10.59 | -6.4% |
| 33 | documents / doc-13655-one | 14,588 | 0 | 7 | 1,249.94 | 1,157.60 | 1,261.69 | 1,168.59 | -7.4% |
| 34 | documents / doc-13655-two | 14,687 | 13,632 | 7 | 127.41 | 115.89 | 139.26 | 126.98 | -8.8% |
| 35 | documents / doc-13655-three | 15,295 | 13,632 | 7 | 185.04 | 170.22 | 197.11 | 181.43 | -8.0% |
| 36 | documents / doc-13655-four | 13,868 | 13,632 | 7 | 72.84 | 64.27 | 84.75 | 75.36 | -11.1% |
| 37 | documents / doc-13655-again | 14,682 | 13,696 | 7 | 120.48 | 110.09 | 132.36 | 121.17 | -8.5% |
| 38 | documents / doc-13655-repeat | 14,682 | 14,682 | 7 | 0.77 | 0.76 | 12.58 | 11.79 | -6.2% |
| 39 | mixed / email | 50 | 0 | 107 | 22.61 | 20.39 | 288.20 | 271.78 | -5.7% |
| 40 | mixed / math | 64 | 0 | 512 | 31.37 | 28.54 | 1,050.14 | 990.07 | -5.7% |
| 41 | mixed / story | 53 | 0 | 512 | 22.54 | 20.22 | 1,634.02 | 1,536.85 | -5.9% |
| 42 | mixed / python | 59 | 0 | 512 | 32.01 | 29.25 | 989.25 | 938.18 | -5.2% |
| 43 | mixed / copy | 715 | 0 | 512 | 89.98 | 82.01 | 744.29 | 706.33 | -5.1% |
| 44 | mixed / sql | 59 | 0 | 512 | 23.80 | 21.39 | 900.03 | 855.73 | -4.9% |
| 45 | mixed / list | 40 | 0 | 512 | 20.75 | 18.42 | 571.45 | 535.86 | -6.2% |
| 46 | mixed / explain | 53 | 0 | 512 | 31.41 | 28.64 | 1,487.64 | 1,405.55 | -5.5% |
| 47 | mixed / longedit | 4,844 | 0 | 317 | 481.13 | 435.18 | 1,491.03 | 1,372.69 | -7.9% |
| 48 | mixed / multilingual | 51 | 0 | 459 | 22.38 | 20.11 | 1,450.54 | 1,365.50 | -5.9% |
| 49 | mixed / json | 54 | 0 | 512 | 31.57 | 28.92 | 1,322.95 | 1,251.40 | -5.4% |
| 50 | mixed / design | 51 | 0 | 329 | 22.54 | 20.08 | 950.53 | 894.99 | -5.8% |

</details>

## Why the schedule changed

[Drake Stapleton’s CUDA.blood](https://github.com/drakestapleton/cuda.blood) pointed us to the [Inkling 2 Mini implementation in Omega](https://github.com/drakestapleton/omega-mv/tree/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2). We studied its [deduplicated expert batches](https://github.com/drakestapleton/omega-mv/blob/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2/emit_batch.om#L3), [fused expert sum and convolution](https://github.com/drakestapleton/omega-mv/blob/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2/emit_fast.om#L2256) and [overlapping attention loads](https://github.com/drakestapleton/omega-mv/blob/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2/emit_fast.om#L1967). Bloodling already grouped experts and fused the sum with convolution. We changed how the GPU divides that work on the RTX 5090. We wrote the server changes in Blood and kept the existing LLVM backend, NVIDIA assembler and driver.

**Size prompt work by the number of visits to each expert.** A long prompt can still send a handful of tokens to one expert. For prompt chunks over 256 rows the [expert projections](gpu/prefill_moe.blood) used to handle every group as a 64-row tile. A group with 32 visits or fewer now takes the smaller path, including the last group of a busy expert. It processes twice as many input channels between barriers. Only active rows store results.

**Share weights across candidates and combine rows in parallel.** Each group now carries its expert ID and visit count together. Both projections skip input reads for unused columns. The launch distributes duplicate slots across the grid so nearby blocks can keep making progress on different experts. The [combination and convolution kernel](gpu/moe.blood) now assigns a warp to each verified row. It sums the eight experts in their original order, rounds once to BF16 and shares the result with the following rows. The first warp saves the history for rollback, and the last updates the live state.

**Read the next keys when there is room.** [Full attention](gpu/attention.blood) still visits keys in the same order. Widths one through seven fetch the next four keys per warp while processing the current group. At eight rows this uses too many registers. The eight-row path keeps 64-bit memory addresses and rollback tags but uses 32-bit position arithmetic within the host’s signed 32-bit context limit.

With 128 threads and 2,080 shared bytes per block, the driver reported capacity for nine blocks per multiprocessor at 56 registers per thread, or ten at 48 registers. Across this card’s 170 multiprocessors the calculated limit changes from 1,530 to 1,700 blocks. The full eight-row grid has 1,536. This explains why the lower-register variant was worth testing. These are theoretical occupancy limits. We did not measure actual occupancy.

The [attention and sampling weights](gpu/window.blood) also reuse the router’s exponential routine. Subtracting the maximum leaves nonpositive inputs, so the saturating operation’s upper clamp never changes the result.

### Would guessing the next experts help?

A separate, untimed replay recorded the routed IDs at all 48 layer visits in each final verification pass. The 4,116 checks covered 18,311 candidate rows. Grouping within each visit reduced 7,031,424 routing slots to 3,931,009 distinct expert groups, a 44.1% reduction **already available to the original server**. The counts describe the work scheduled. We did not count physical memory transactions. The eight-row checks averaged 29.82 distinct experts across 64 selections. That distribution informed the [new synthetic fixture](verify/tools/moe.inc).

We also tried guessing which experts would be active at the next visit in an offline replay. Each method picked eight IDs per visit. Each prediction could use the current visit’s routes and statistics from previously completed rounds. A hit means the next visit used that ID in any row. The 193,452 predictions cover visits 2 through 48. Each route history is specific to its position in the 48-visit plan.

| Eight guesses per visit | Guesses used | Share of distinct demand covered |
| --- | ---: | ---: |
| Most frequent at that visit in earlier rounds | 47.1% | 19.0% |
| Learned co-occurrence with the current row’s experts | 70.3% | 28.4% |
| Most frequent at that visit in the preceding round | 71.8% | 29.0% |
| Recent history, exponentially weighted | 74.2% | 30.0% |
| Recent history plus this batch’s previous trip through the same layer | 77.5% | 31.3% |
| Both signals plus learned co-occurrence | **81.3%** | **32.8%** |

For co-occurrence we counted every source and destination pairing within each row, divided each source’s counts by its total and summed those conditional scores across the current rows. Lower IDs resolved ties. This tests the idea behind [Omega’s predictor](https://github.com/drakestapleton/omega-mv/blob/ded69d01e56a919eb21bc9f11da165d6b136d594/om/gpu/inkling2/arboris/prefetch.om) with our own dense counts. Omega tracks up to 16 targets per source and shares statistics across some loop passes. Our replay keeps all 128 and distinguishes each visit.

The [combined rule](trace_experts.py) tracks a moving average of each expert’s fraction of rows at each visit, giving the newest round a quarter of the weight. Multiply by the current width, add the conditional score, then add the expert’s count from 12 visits ago for passes two and three through the [looped layers](../../config.blood). Only completed visits contribute. Histories persist across requests in this replay.

The combined rule hit 1,257,597 times in 1,547,616 guesses. A high hit rate still left two thirds of the 3,832,272 distinct expert needs uncovered. This replay measures prediction quality on the same workload. We did not measure transfer time or test a second model. All weights already fit on this card. We left speculative expert transfers out of the server.

## Prompt processing and drafting

These are isolated runners, timed separately from HTTP. Each program used the same patched Blood host compiler. The three builds were previous Blood (P), release CUDA kernels (C), and tuned Blood (B). Change is the rate difference from previous Blood. Higher is better.

### Prefill

The draft weights stayed loaded. We timed 12 fresh processes in P C B B C P / B C P P C B order. Each process ran one excluded warm-up and two timed sweeps. Rate is prompt length divided by the median of eight timings per build at that length. The winning next token matched at every length.

Compared with previous Blood, rates through 256 tokens changed by at most 0.2%. The first tested length above the 256-token dispatch threshold was 512 tokens, where throughput rose 10.9%. At 1,024 tokens prefill reached **12,840 tokens/s**. At the full 65,536 tokens it reached **9,388 tokens/s**.

| Prompt tokens | Previous tok/s | Tuned tok/s | Rate change | CUDA tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 745.6 | 746.0 | +0.1% | 645.8 |
| 25 | 1,722.8 | 1,724.5 | +0.1% | 1,505.2 |
| 64 | 3,683.4 | 3,681.3 | -0.1% | 3,326.5 |
| 128 | 5,764.2 | 5,768.3 | +0.1% | 5,429.9 |
| 256 | 8,323.4 | 8,332.3 | +0.1% | 8,012.0 |
| 512 | 10,150.9 | 11,253.8 | +10.9% | 10,174.3 |
| 1,024 | 12,130.9 | 12,840.1 | +5.8% | 11,886.5 |
| 2,048 | 11,789.5 | 12,413.4 | +5.3% | 11,304.9 |
| 8,192 | 11,437.2 | 11,982.0 | +4.8% | 10,924.3 |
| 32,768 | 10,266.4 | 10,721.6 | +4.4% | 9,860.2 |
| 65,536 | 9,030.3 | 9,387.6 | +4.0% | 8,708.8 |

### Decode

Each mode ran in P C B B C P order with fresh processes, one warm-up and three measured sweeps each. The [test runner](host/trial.py) requested up to 256 tokens on each of five prompts, or six for the cache sequence. Rate counts tokens after the first output divided by total decode seconds.

| Decode mode | Previous tok/s | Tuned tok/s | Rate change | CUDA tok/s |
| --- | ---: | ---: | ---: | ---: |
| One token at a time | 240.5 | 242.2 | +0.7% | 227.2 |
| Chunked target only | 240.4 | 242.1 | +0.7% | 227.4 |
| DFlash2, fixed eight | 569.6 | 583.2 | +2.4% | 555.4 |
| DFlash2, adaptive | 586.0 | 596.3 | +1.8% | 566.0 |
| Six-request reuse sequence | 334.3 | 338.1 | +1.1% | 313.8 |

**Adaptive DFlash2 ran at 2.46× chunked target-only speed in tuned Blood.** Both loaded the same draft weights. The fixed-width, adaptive and chunked target-only runs agreed on every output token. The single-token diagnostic processes input one position at a time, which changes numerical rounding. Its output differed from chunked ingestion on 3 of five prompts in all three builds.

<details>
<summary>Token counts and draft decisions per sweep</summary>

| Mode | Generated | Draft rounds | Rows verified | Drafts accepted | Reused prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single token | 964 | 0 | 0 | 0 | 0 |
| Chunked target | 967 | 0 | 0 | 0 | 0 |
| Fixed eight | 967 | 196 | 1,568 | 778 | 0 |
| Adaptive | 967 | 209 | 1,294 | 765 | 0 |
| Reuse | 1,445 | 573 | 2,086 | 869 | 7,965 |

Accepted counts include proposals discarded at the generation limit. The cache sequence uses different prompts. Counts matched across all three builds.

</details>

## Individual GPU operations

The [test harness](verify/measure.cpp) times captured graphs with CUDA events. Each figure below is the median of 24 passes with rotating and reversed order. We loaded the previous GPU binary alongside the tuned binary and the CUDA library, using the corresponding launch code for each. All three ran on the same inputs. These timings help locate improvements and regressions. They cannot be added to predict request time.

- At 32,768 prior tokens, eight-row full attention dropped from **591.91 to 495.59 µs** (16.3% less time). Widths five through seven were within 0.3% of the previous server.
- All 34 decode expert shapes had lower medians than both controls. The 512-row MXFP8 prompt projections went from **930.79 to 773.40 µs**. CUDA still won that case at 726.35 µs and beat the tuned server on five of eight prompt expert shapes.

<details>
<summary>All 68 measured shapes for attention and experts in the three-way comparison</summary>

| Operation | Rows | Prior tokens or experts | Previous, µs | Tuned, µs | Change | CUDA, µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window attention | 1 | 123 | 6.74 | 6.76 | +0.2% | 7.04 |
| Window attention | 4 | 123 | 8.76 | 8.59 | -1.9% | 8.36 |
| Window attention | 8 | 123 | 10.62 | 10.64 | +0.2% | 10.57 |
| Window attention | 1 | 2,048 | 18.37 | 18.54 | +0.9% | 20.60 |
| Window attention | 4 | 2,048 | 20.85 | 21.14 | +1.4% | 22.94 |
| Window attention | 8 | 2,048 | 28.30 | 29.40 | +3.9% | 31.86 |
| Window attention | 1 | 8,905 | 18.29 | 18.30 | +0.1% | 20.38 |
| Window attention | 4 | 8,905 | 21.10 | 21.40 | +1.4% | 23.17 |
| Window attention | 8 | 8,905 | 27.81 | 28.65 | +3.0% | 31.08 |
| Full attention | 1 | 123 | 6.47 | 6.27 | -3.2% | 7.20 |
| Full attention | 4 | 123 | 7.52 | 7.30 | -3.0% | 8.07 |
| Full attention | 8 | 123 | 9.59 | 9.38 | -2.1% | 10.09 |
| Full attention | 1 | 2,048 | 13.93 | 13.25 | -4.9% | 17.03 |
| Full attention | 4 | 2,048 | 23.46 | 23.24 | -0.9% | 25.44 |
| Full attention | 8 | 2,048 | 42.79 | 39.65 | -7.3% | 40.52 |
| Full attention | 1 | 8,905 | 33.94 | 29.77 | -12.3% | 41.97 |
| Full attention | 4 | 8,905 | 72.74 | 72.40 | -0.5% | 82.98 |
| Full attention | 8 | 8,905 | 156.99 | 137.35 | -12.5% | 147.39 |
| Full attention | 1 | 32,768 | 151.10 | 135.18 | -10.5% | 157.03 |
| Full attention | 2 | 32,768 | 164.29 | 151.43 | -7.8% | 185.18 |
| Full attention | 3 | 32,768 | 208.04 | 204.27 | -1.8% | 229.92 |
| Full attention | 4 | 32,768 | 262.66 | 261.41 | -0.5% | 300.24 |
| Full attention | 5 | 32,768 | 322.84 | 323.08 | +0.1% | 357.84 |
| Full attention | 6 | 32,768 | 383.46 | 383.59 | 0.0% | 420.89 |
| Full attention | 7 | 32,768 | 446.34 | 447.42 | +0.2% | 483.07 |
| Full attention | 8 | 32,768 | 591.91 | 495.59 | -16.3% | 519.33 |
| Decode NVFP4 | 1 | 8 | 13.59 | 12.89 | -5.2% | 14.15 |
| Decode NVFP4 | 2 | 15 | 22.49 | 20.43 | -9.2% | 24.47 |
| Decode NVFP4 | 3 | 22 | 38.76 | 35.75 | -7.8% | 41.72 |
| Decode NVFP4 | 4 | 29 | 78.08 | 76.58 | -1.9% | 78.11 |
| Decode NVFP4 | 5 | 35 | 99.84 | 97.83 | -2.0% | 98.90 |
| Decode NVFP4 | 6 | 39 | 112.65 | 110.30 | -2.1% | 111.46 |
| Decode NVFP4 | 7 | 44 | 126.84 | 123.51 | -2.6% | 124.82 |
| Decode NVFP4 | 8 | 49 | 140.20 | 136.90 | -2.4% | 138.64 |
| Decode NVFP4 | 8 | 8 | 27.38 | 23.30 | -14.9% | 31.49 |
| Decode NVFP4 | 8 | 64 | 179.71 | 176.91 | -1.6% | 177.34 |
| Decode NVFP4, matched overlap | 2 | 12 | 19.64 | 17.75 | -9.6% | 21.41 |
| Decode NVFP4, matched overlap | 3 | 16 | 25.56 | 22.44 | -12.2% | 26.55 |
| Decode NVFP4, matched overlap | 4 | 19 | 31.18 | 26.90 | -13.7% | 32.86 |
| Decode NVFP4, matched overlap | 5 | 22 | 40.29 | 34.24 | -15.0% | 42.06 |
| Decode NVFP4, matched overlap | 6 | 25 | 56.59 | 52.13 | -7.9% | 56.91 |
| Decode NVFP4, matched overlap | 7 | 27 | 66.71 | 62.28 | -6.6% | 66.03 |
| Decode NVFP4, matched overlap | 8 | 30 | 86.95 | 83.53 | -3.9% | 87.01 |
| Decode MXFP8 | 1 | 8 | 16.71 | 16.64 | -0.4% | 27.47 |
| Decode MXFP8 | 2 | 16 | 80.53 | 80.00 | -0.7% | 80.95 |
| Decode MXFP8 | 3 | 23 | 118.48 | 118.30 | -0.2% | 118.45 |
| Decode MXFP8 | 4 | 30 | 153.28 | 152.23 | -0.7% | 152.76 |
| Decode MXFP8 | 5 | 33 | 168.51 | 166.91 | -0.9% | 167.35 |
| Decode MXFP8 | 6 | 38 | 193.44 | 191.13 | -1.2% | 191.75 |
| Decode MXFP8 | 7 | 41 | 209.16 | 205.64 | -1.7% | 206.51 |
| Decode MXFP8 | 8 | 46 | 234.03 | 229.84 | -1.8% | 231.08 |
| Decode MXFP8 | 8 | 8 | 37.27 | 34.07 | -8.6% | 44.79 |
| Decode MXFP8 | 8 | 64 | 319.58 | 316.69 | -0.9% | 317.33 |
| Decode MXFP8, matched overlap | 2 | 12 | 31.42 | 30.47 | -3.0% | 41.83 |
| Decode MXFP8, matched overlap | 3 | 16 | 83.86 | 81.80 | -2.5% | 83.20 |
| Decode MXFP8, matched overlap | 4 | 19 | 101.59 | 99.07 | -2.5% | 100.18 |
| Decode MXFP8, matched overlap | 5 | 22 | 117.47 | 113.55 | -3.3% | 114.99 |
| Decode MXFP8, matched overlap | 6 | 25 | 133.13 | 128.30 | -3.6% | 129.89 |
| Decode MXFP8, matched overlap | 7 | 27 | 144.15 | 138.12 | -4.2% | 140.11 |
| Decode MXFP8, matched overlap | 8 | 30 | 159.90 | 152.77 | -4.5% | 155.63 |
| Prompt NVFP4 | 64 | 128 | 441.50 | 441.27 | -0.1% | 443.04 |
| Prompt NVFP4 | 256 | 128 | 490.55 | 490.41 | 0.0% | 472.84 |
| Prompt NVFP4 | 512 | 128 | 841.83 | 710.54 | -15.6% | 688.14 |
| Prompt NVFP4 | 1024 | 128 | 1,162.38 | 1,045.23 | -10.1% | 1,073.78 |
| Prompt MXFP8 | 64 | 125 | 628.98 | 629.30 | +0.1% | 638.44 |
| Prompt MXFP8 | 256 | 128 | 667.42 | 667.73 | 0.0% | 661.52 |
| Prompt MXFP8 | 512 | 128 | 930.79 | 773.40 | -16.9% | 726.35 |
| Prompt MXFP8 | 1024 | 128 | 1,172.43 | 1,090.86 | -7.0% | 1,088.06 |

The third column gives the number of prior tokens for attention or distinct expert count for expert operations. Rows marked “matched overlap” approximate the number of distinct experts we observed at each verification width. The other expert cases use randomized or extreme overlap patterns. Changes are relative to previous Blood. Negative means less time.

</details>

## Correctness and limits

- We checked all 50 request identities, output and reasoning hashes, finish reasons and token counts, including the exact number of reused tokens per request, in every pass.
- [Instrumented servers](trace_rounds.py) matched on **12,255 token IDs**, **28,812 draft proposals** and **4,116** acceptance decisions and bonus tokens. The combined trace also matched the [original experiment](results.md). The expert probe reads only the final verification pass when sampling requires a replay. All route IDs matched an earlier untimed capture, in order.
- Rebuilding the old server and its three benchmark programs from the archived source reproduced every measured binary byte for byte.
- The [score audit](benchmark.py) compared **340,098,600** FP32 scores byte for byte. It covered the final vocabulary at 42 prompt lengths through 65,536 tokens and every vocabulary in a separate 1,658-position single-token replay.
- The [prefix test](../../tests/test_prefix_cache.py) matched **70 cold and warm request pairs** across session changes, edits and ring wraparound. The HTTP benchmark checks responses after reusing prefixes in normal streaming sessions.
- All **68,532 exact comparisons** across 16 kernel groups passed, including guard checks. The independent comparison rejected a planted bit change in every group. The timed subset covered 166 shapes in 15 groups. The draft preparation and rollback check was correctness-only. The release passed the Blood checker and all three VM tests.
- The live Blood process loaded the NVIDIA driver. Only the CUDA control loaded the custom CUDA library and CUDA runtime. NVIDIA Compute Sanitizer could not initialize the WDDM debugger on this WSL2 machine. Device memory safety remains unverified by the sanitizer.
- The results cover one model, one card and one client. Short timings can shift with host scheduling. The test does not rank programming languages or other inference engines.

The SHA-256 digest of the combined token and draft trace is `56432f67c9edb9f2bd01c5218ba7036f4ba3efd2e4a40dcd87276e623a7db83c`. The [route analysis](trace_experts.py) writes its counts to `rounds/experts.json` when enabled.

## Repeat the comparison

Run the [standard CUDA comparison](README.md#reproduce-the-comparison) for correctness, cache checks and independent timings. To compare the two Blood servers, keep the same model directories and build [the previous source](https://github.com/TrickRiggin/bloodling/tree/766bae5ad15b85ee71515ea6d803519c52a8dd9a) in a separate output directory. The comparison needs Git history through that commit. The compiler patch is unchanged. The block below reuses the already-built compiler and leaves the checkout and both servers intact.

```bash
set -euo pipefail
run="$(mktemp -d)"
mkdir "$run/previous" "$run/build"
git archive 766bae5ad15b85ee71515ea6d803519c52a8dd9a | tar -x -C "$run/previous"
ln -s "$(realpath "$BLOOD_GPU_BUILD/toolchain")" "$run/build/toolchain"
BLOOD_GPU_BUILD="$run/build" bash "$run/previous/experiments/nvptx/build.sh" server
lanes=greedy,sampled,direct,prefix,documents,context-8192,context-32768,mixed
for i in 0 1 2 3 4 5 6 7; do
    case "$i" in
        0|3|5|6) root="$run/build/bin" ;;
        *) root="$BLOOD_GPU_BUILD/bin" ;;
    esac
    python3 -B tests/bench_server.py --root "$root" --ctx 65536 --tokens 512 \
        --lanes "$lanes" >"$run/$i.jsonl" 2>"$run/$i.log"
done
python3 -B tests/compare_runs.py "$run"/{0,1,2,3}.jsonl
python3 -B tests/compare_runs.py "$run"/{5,4,7,6}.jsonl
python3 -B - "$run" <<'PY'
import json, statistics, sys
from pathlib import Path
data = {"previous": [], "tuned": []}
reference = None
for i in range(8):
    rows = list(map(json.loads, (Path(sys.argv[1]) / f"{i}.jsonl").read_text().splitlines()))
    sig = [{k: v for k, v in r.items() if k not in ("ttft_ms", "decode_s", "wall_s")} for r in rows]
    if reference is None:
        reference = sig
    if len(rows) != 50 or sig != reference:
        raise ValueError(f"Output, order or usage changed in pass {i}")
    key = "previous" if i in (0, 3, 5, 6) else "tuned"
    data[key].append(sum(r["wall_s"] for r in rows))
for name, times in data.items():
    print(name, times, statistics.mean(times))
PY
```

<details>
<summary>Optional three-way prefill and decode runs</summary>

In the same shell, build the previous runners with the same CUDA reference. This reuses the model and compiler paths from the standard comparison and writes the individual samples into the temporary directory above.

```bash
mkdir -p "$run/previous/cuda/build"
cp cuda/build/libbloodling_cuda.so "$run/previous/cuda/build/"
BLOOD_GPU_BUILD="$run/build" bash "$run/previous/experiments/nvptx/build.sh" runners
python3 -B - "$run" <<'PY'
import os, sys
from pathlib import Path

sys.path.insert(0, "experiments/nvptx")
from benchmark import BIN, HERE, LENGTHS, run

out = Path(sys.argv[1])
model = Path(os.environ["INKLING_MODEL_DIR"]).resolve(strict=True)
draft = Path(os.environ["INKLING_DFLASH_DIR"]).resolve(strict=True)

def programs(order, kind):
    paths = {"P": out / "build/bin" / f"blood_{kind}",
             "C": BIN / f"ref_{kind}", "B": BIN / f"blood_{kind}"}
    return [paths[k] for k in order]

for i, exe in enumerate(programs("PCBBCPBCPPCB", "prefill")):
    run([exe, model, draft, "3", "-", *map(str, LENGTHS)],
        out / f"prefill-{i:02d}.out", cuda=exe.name.startswith("ref_"))

for mode in ("greedy", "target", "fixed", "adaptive", "cache"):
    kind = "greedy" if mode == "greedy" else "spec"
    flags = [] if kind == "greedy" else ["--draft", draft, "--mode", mode]
    if mode == "cache":
        flags.append("--reuse")
    run([sys.executable, HERE / "host/trial.py", model, out / mode,
         *programs("PCBBCP", kind), "--tokens", "256", "--rounds", "3", *flags],
        out / f"{mode}.txt", cuda=True)
PY
```

For prefill, use lines beginning with `prefill` (sweep, length, nanoseconds, winning token ID). Check that the IDs for a given length agree before computing rates. For decode, each numbered JSONL file holds one process. Discard sweep zero in both tests. The third and fourth processes in each decode run are the tuned server.

</details>

The optional [expert probe](trace_rounds.py) records the final expert IDs for replay. It adds synchronization and should stay out of timed runs.

**TL;DR** The same 50 requests finished 0.82 seconds sooner than in the previous Blood build and 2.78 seconds sooner than with our CUDA release. The first words of a fresh 13,977-token document arrived 73 ms sooner than in the previous Blood build. The tuned build remains opt-in.
