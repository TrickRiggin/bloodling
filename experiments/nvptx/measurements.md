# RTX 5090 measurements, December 31, 2026

[Original 86-kernel results](results.md) · [Reproduce that run](https://github.com/TrickRiggin/bloodling/blob/766bae5ad15b85ee71515ea6d803519c52a8dd9a/experiments/nvptx/README.md#reproduce-the-comparison) · [Newer measurements](tuning.md)

## All 50 requests

Every row uses the same request in four processes per build. Prompt, reused and output counts are per request. First output is the median time in milliseconds to the first nonempty reasoning or content event. Total is mean request time in milliseconds through the complete stream. The full response, reasoning, finish reason and usage counts matched in all eight runs.

| # | Workload | Case | Prompt | Reused | Output | Reasoning | Finish | First CUDA | First Blood | Total CUDA | Total Blood |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Greedy | chat-trench | 58 | 0 | 512 | 510 | length | 33.48 | 30.79 | 1,399.20 | 1,332.82 |
| 2 | Greedy | chat-cooling | 50 | 0 | 512 | 510 | length | 32.26 | 30.05 | 1,605.27 | 1,519.47 |
| 3 | Greedy | code-parser | 73 | 0 | 512 | 510 | length | 34.10 | 31.80 | 1,283.85 | 1,233.09 |
| 4 | Greedy | code-ring | 74 | 0 | 512 | 510 | length | 33.50 | 31.21 | 1,269.96 | 1,217.20 |
| 5 | Sampled | chat-trench | 58 | 0 | 512 | 510 | length | 33.04 | 30.26 | 1,741.38 | 1,614.43 |
| 6 | Sampled | chat-cooling | 50 | 0 | 512 | 510 | length | 31.77 | 28.94 | 1,848.44 | 1,713.63 |
| 7 | Sampled | code-parser | 73 | 0 | 512 | 510 | length | 33.58 | 30.91 | 1,235.50 | 1,168.70 |
| 8 | Sampled | code-ring | 74 | 0 | 512 | 510 | length | 33.98 | 31.41 | 1,292.36 | 1,217.69 |
| 9 | Reasoning off | chat-trench | 58 | 0 | 499 | 0 | stop | 23.73 | 21.35 | 1,484.79 | 1,414.83 |
| 10 | Reasoning off | chat-cooling | 50 | 0 | 455 | 0 | stop | 22.87 | 20.54 | 1,266.77 | 1,207.24 |
| 11 | Reasoning off | code-parser | 73 | 0 | 417 | 0 | stop | 24.53 | 22.46 | 1,092.92 | 1,049.54 |
| 12 | Reasoning off | code-ring | 74 | 0 | 480 | 0 | stop | 25.17 | 23.09 | 1,411.75 | 1,347.62 |
| 13 | Prefix | short-cold | 479 | 0 | 7 | 0 | stop | 56.66 | 59.84 | 66.00 | 69.07 |
| 14 | Prefix | short-repeat | 479 | 479 | 7 | 0 | stop | 0.57 | 0.55 | 9.88 | 9.69 |
| 15 | Prefix | short-append | 502 | 448 | 7 | 0 | stop | 26.52 | 23.24 | 35.67 | 32.19 |
| 16 | Prefix | short-edit | 479 | 448 | 7 | 0 | stop | 25.16 | 21.50 | 34.18 | 30.35 |
| 17 | Prefix | medium-cold | 3,658 | 0 | 7 | 0 | stop | 374.14 | 360.84 | 403.20 | 388.36 |
| 18 | Prefix | medium-repeat | 3,658 | 3,658 | 7 | 0 | stop | 0.78 | 0.80 | 29.80 | 28.27 |
| 19 | Prefix | medium-append | 3,681 | 3,648 | 7 | 0 | stop | 29.38 | 24.66 | 39.85 | 34.76 |
| 20 | Prefix | medium-edit | 3,658 | 3,648 | 7 | 0 | stop | 25.59 | 20.11 | 65.75 | 58.21 |
| 21 | Prefix | long-cold | 13,977 | 0 | 7 | 0 | stop | 1,383.72 | 1,332.11 | 1,414.07 | 1,361.55 |
| 22 | Prefix | long-repeat | 13,977 | 13,977 | 7 | 0 | stop | 0.98 | 0.85 | 31.59 | 30.20 |
| 23 | Prefix | long-append | 14,000 | 13,952 | 7 | 0 | stop | 36.36 | 31.47 | 48.06 | 42.84 |
| 24 | Prefix | long-edit | 13,977 | 13,952 | 7 | 0 | stop | 34.74 | 29.66 | 65.72 | 59.32 |
| 25 | 8K context | handoff | 8,246 | 0 | 512 | 0 | length | 694.50 | 649.27 | 2,438.25 | 2,283.04 |
| 26 | 32K context | handoff | 32,822 | 0 | 320 | 0 | stop | 2,987.13 | 2,805.96 | 4,290.17 | 4,034.66 |
| 27 | Shared system | doc-3465-one | 4,398 | 0 | 7 | 0 | stop | 398.72 | 382.90 | 409.25 | 392.92 |
| 28 | Shared system | doc-3465-two | 4,497 | 3,456 | 7 | 0 | stop | 119.78 | 118.65 | 130.44 | 128.75 |
| 29 | Shared system | doc-3465-three | 5,105 | 3,456 | 7 | 0 | stop | 173.18 | 170.79 | 183.87 | 181.07 |
| 30 | Shared system | doc-3465-four | 3,678 | 3,456 | 7 | 0 | stop | 62.83 | 55.86 | 73.50 | 65.98 |
| 31 | Shared system | doc-3465-again | 4,492 | 3,456 | 7 | 0 | stop | 118.16 | 116.46 | 128.91 | 126.61 |
| 32 | Shared system | doc-3465-repeat | 4,492 | 4,492 | 7 | 0 | stop | 0.69 | 0.76 | 11.29 | 10.88 |
| 33 | Shared system | doc-13655-one | 14,588 | 0 | 7 | 0 | stop | 1,249.33 | 1,174.48 | 1,260.76 | 1,186.03 |
| 34 | Shared system | doc-13655-two | 14,687 | 13,632 | 7 | 0 | stop | 127.48 | 126.23 | 139.30 | 137.79 |
| 35 | Shared system | doc-13655-three | 15,295 | 13,632 | 7 | 0 | stop | 185.14 | 181.39 | 197.12 | 193.02 |
| 36 | Shared system | doc-13655-four | 13,868 | 13,632 | 7 | 0 | stop | 72.67 | 64.65 | 84.53 | 76.15 |
| 37 | Shared system | doc-13655-again | 14,682 | 13,696 | 7 | 0 | stop | 120.62 | 118.58 | 132.38 | 130.00 |
| 38 | Shared system | doc-13655-repeat | 14,682 | 14,682 | 7 | 0 | stop | 0.86 | 0.81 | 12.64 | 12.22 |
| 39 | Mixed | email | 50 | 0 | 107 | 0 | stop | 22.66 | 20.24 | 288.04 | 276.35 |
| 40 | Mixed | math | 64 | 0 | 512 | 510 | length | 31.29 | 28.78 | 1,050.11 | 1,007.36 |
| 41 | Mixed | story | 53 | 0 | 512 | 0 | length | 22.69 | 20.33 | 1,637.50 | 1,554.71 |
| 42 | Mixed | python | 59 | 0 | 512 | 510 | length | 32.19 | 29.44 | 990.47 | 953.69 |
| 43 | Mixed | copy | 715 | 0 | 512 | 0 | length | 90.04 | 89.21 | 744.89 | 726.87 |
| 44 | Mixed | sql | 59 | 0 | 512 | 0 | length | 23.85 | 21.38 | 899.53 | 872.53 |
| 45 | Mixed | list | 40 | 0 | 512 | 0 | length | 20.77 | 18.57 | 571.26 | 549.93 |
| 46 | Mixed | explain | 53 | 0 | 512 | 510 | length | 31.48 | 28.93 | 1,490.37 | 1,424.78 |
| 47 | Mixed | longedit | 4,844 | 0 | 317 | 0 | stop | 480.29 | 463.50 | 1,490.72 | 1,414.49 |
| 48 | Mixed | multilingual | 51 | 0 | 459 | 0 | stop | 22.48 | 20.17 | 1,451.09 | 1,384.17 |
| 49 | Mixed | json | 54 | 0 | 512 | 510 | length | 31.64 | 29.01 | 1,322.82 | 1,269.23 |
| 50 | Mixed | design | 51 | 0 | 329 | 0 | stop | 22.50 | 20.16 | 951.51 | 906.69 |

### Streaming rates

Tokens per second after first output, pooled over the four repetitions. The seven-token retrieval answers often arrive in one speculative burst, so their request times above are more useful than a decode rate.

| # | Workload | Case | CUDA | Blood | Change |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Greedy | chat-trench | 374.18 | 392.48 | +4.9% |
| 2 | Greedy | chat-cooling | 324.87 | 343.10 | +5.6% |
| 3 | Greedy | code-parser | 408.91 | 425.41 | +4.0% |
| 4 | Greedy | code-ring | 413.30 | 430.89 | +4.3% |
| 5 | Sampled | chat-trench | 299.13 | 322.58 | +7.8% |
| 6 | Sampled | chat-cooling | 281.29 | 303.33 | +7.8% |
| 7 | Sampled | code-parser | 425.19 | 449.15 | +5.6% |
| 8 | Sampled | code-ring | 406.09 | 430.79 | +6.1% |
| 9 | Reasoning off | chat-trench | 340.88 | 357.40 | +4.8% |
| 10 | Reasoning off | chat-cooling | 367.51 | 385.30 | +4.8% |
| 11 | Reasoning off | code-parser | 389.40 | 405.07 | +4.0% |
| 12 | Reasoning off | code-ring | 345.47 | 361.66 | +4.7% |
| 25 | 8K context | handoff | 293.04 | 312.81 | +6.7% |
| 26 | 32K context | handoff | 244.66 | 259.70 | +6.1% |
| 39 | Mixed | email | 399.51 | 414.18 | +3.7% |
| 40 | Mixed | math | 501.60 | 522.24 | +4.1% |
| 41 | Mixed | story | 316.46 | 333.05 | +5.2% |
| 42 | Mixed | python | 533.28 | 552.94 | +3.7% |
| 43 | Mixed | copy | 780.44 | 801.44 | +2.7% |
| 44 | Mixed | sql | 583.62 | 600.43 | +2.9% |
| 45 | Mixed | list | 928.46 | 961.74 | +3.6% |
| 46 | Mixed | explain | 350.29 | 366.10 | +4.5% |
| 47 | Mixed | longedit | 312.78 | 332.29 | +6.2% |
| 48 | Mixed | multilingual | 320.61 | 335.79 | +4.7% |
| 49 | Mixed | json | 395.78 | 412.05 | +4.1% |
| 50 | Mixed | design | 353.10 | 370.01 | +4.8% |

## Kernel checks

Counts include the diagnostic variants. The byte count is the size of one side of the full comparison. Each group also passed the planted-fault control on up to 512 KiB of packed output. `draft` has a correctness test here. The full DFlash2 timings are in the [decode results](results.md#drafting).

| Group | Exact checks | Compared bytes | Timed shapes | SHA-256 of the compared stream |
| --- | ---: | ---: | ---: | --- |
| `argmax` | 1,460 | 1,191,000 | 8 | `da833efe02fa09697f4530779d73f8b0c97e4e79436d7396bb8c8c98ea3302bb` |
| `router` | 512 | 73,728 | 8 | `762a95ee2d5ec656843bf4bdb7a33398a88d384ca3fb659afb08d74cfe548291` |
| `window` | 1,376 | 50,724,864 | 7 | `be9f70b724e9355ee33c6dce4509e83cf8e14f2156c44feb310d8e5dd7ff05bd` |
| `head` | 593 | 58,918,240 | 16 | `68550a86a471affd11aff8211e543acdc5976fd9f2489b2dfad17a2d98f304aa` |
| `moe` | 576 | 48,660,480 | 20 | `d3c023099dea06dccf16884929704e200db16424973eba737ede301fb500d996` |
| `dense` | 254 | 51,526,344 | 12 | `1cdd132fb71f043d49a1c500b9b19590d6e259e4fa33e82eb99c6a0cb1bbcc6f` |
| `norm` | 296 | 18,247,680 | 6 | `ea0e462ac7a1ef6a721246f098fdee311278c09e9d5370556a1564ff59d83124` |
| `mix` | 2,016 | 143,327,232 | 4 | `9ed462ae173215aa535ab2e1f8a4afcb5cdba411aea40cb1aba9d7ef8e49a91a` |
| `attn` | 2,289 | 31,440,896 | 18 | `232124682c6a2d871e4ebbe86a7dad2fee3d18f8398529bd9da3cb9e62ee5432` |
| `draft` | 8,694 | 58,062,336 | 0 | `65a1702933975a222d95d65a026f8d7fa23e228b76bd305dc8d2184633d01f31` |
| `pick` | 776 | 96,000 | 2 | `8bb85d55b8f1063b8630c03f480d0c74aa6014dda2858b6652cdf2541dfc7143` |
| `pgate` | 136 | 246,686,656 | 9 | `65fd27ac7826ced2cc724b1abd9b5132a04a972a68e2b9c42a64b3544c52a813` |
| `pdense` | 84 | 483,274,240 | 9 | `30576bf088f10340e4280794a9b9e63521ccf8f5a62a0b360ed8e939ff498d5d` |
| `pmoe` | 270 | 635,351,040 | 8 | `308f517ab5bba735696f8d814cff67252688c6fc2c0e8849aee6cc67259aee6a` |
| `pattn` | 44,981 | 243,568,652 | 12 | `a3d944a3de2cd50e395b7af037df70d7cbffba8fce65eea1fae8c30bd66669a5` |
| `sample` | 2,161 | 67,121,824 | 5 | `3530cf6195fc25c42c286a6f469659dc488e6cf37058070fd98e3b4edfe38cd2` |
| **Total** | **66,474** | **2,138,271,212** | **144** | |

## All kernel timings

Median microseconds per operation, lower is better. Each entry uses 24 rounds of GPU event timing after warm-up, with rotating and reversed order. The harness records repeated operations in a graph. These numbers exclude the rest of inference. Different shapes occur at very different frequencies, so averaging them would give a misleading estimate of server speed.

Rows and size are the harness parameters. Depending on the [test](verify/tools), size is a width, context extent, expert count or another operation-specific parameter. CUDA is Bloodling's release implementation. Blood is the candidate in the harness. The extra CUDA column is a second implementation using the corresponding tile, ranking or window strategy where available. A negative time change favors Blood.

| Group | Op | Rows | Size | CUDA µs | Blood µs | Time change | Extra CUDA µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| argmax | argmax | 1 | 200,058 | 13.012 | 2.063 | -84.1% | 2.203 |
| argmax | argmax | 2 | 200,058 | 13.237 | 2.233 | -83.1% | 2.320 |
| argmax | argmax | 3 | 200,058 | 13.490 | 2.449 | -81.8% | 2.515 |
| argmax | argmax | 4 | 200,058 | 13.555 | 2.832 | -79.1% | 3.282 |
| argmax | argmax | 5 | 200,058 | 13.565 | 3.153 | -76.8% | 3.412 |
| argmax | argmax | 6 | 200,058 | 13.695 | 3.304 | -75.9% | 3.603 |
| argmax | argmax | 7 | 200,058 | 13.753 | 3.535 | -74.3% | 4.176 |
| argmax | argmax | 8 | 200,058 | 13.800 | 3.726 | -73.0% | 4.366 |
| attn | ring | 1 | 123 | 7.062 | 6.777 | -4.0% |  |
| attn | ring | 4 | 123 | 8.350 | 9.026 | +8.1% |  |
| attn | ring | 8 | 123 | 10.616 | 10.809 | +1.8% |  |
| attn | ring | 1 | 2,048 | 20.608 | 18.336 | -11.0% |  |
| attn | ring | 4 | 2,048 | 22.881 | 20.870 | -8.8% |  |
| attn | ring | 8 | 2,048 | 31.433 | 28.114 | -10.6% |  |
| attn | ring | 1 | 8,905 | 20.606 | 18.301 | -11.2% |  |
| attn | ring | 4 | 8,905 | 23.147 | 21.139 | -8.7% |  |
| attn | ring | 8 | 8,905 | 30.522 | 27.607 | -9.5% |  |
| attn | full | 1 | 123 | 7.256 | 6.486 | -10.6% |  |
| attn | full | 4 | 123 | 8.041 | 7.508 | -6.6% |  |
| attn | full | 8 | 123 | 10.078 | 9.578 | -5.0% |  |
| attn | full | 1 | 2,048 | 17.031 | 13.818 | -18.9% |  |
| attn | full | 4 | 2,048 | 24.817 | 23.441 | -5.5% |  |
| attn | full | 8 | 2,048 | 40.106 | 42.441 | +5.8% |  |
| attn | full | 1 | 8,905 | 42.111 | 34.101 | -19.0% |  |
| attn | full | 4 | 8,905 | 81.892 | 72.646 | -11.3% |  |
| attn | full | 8 | 8,905 | 147.413 | 156.959 | +6.5% |  |
| dense | proj | 1 | 8,600 | 8.351 | 6.075 | -27.2% |  |
| dense | proj | 1 | 8,664 | 8.742 | 6.694 | -23.4% |  |
| dense | conv | 1 | 2,304 | 4.130 | 3.179 | -23.0% |  |
| dense | proj | 4 | 8,600 | 9.252 | 7.092 | -23.3% |  |
| dense | proj | 4 | 8,664 | 9.889 | 7.780 | -21.3% |  |
| dense | conv | 4 | 2,304 | 4.770 | 3.871 | -18.8% |  |
| dense | proj | 8 | 8,600 | 10.540 | 9.003 | -14.6% |  |
| dense | proj | 8 | 8,664 | 11.175 | 9.760 | -12.7% |  |
| dense | conv | 8 | 2,304 | 5.792 | 4.909 | -15.2% |  |
| dense | draft | 8 | 2,304 | 7.345 | 5.826 | -20.7% |  |
| dense | draft | 1,024 | 9,216 | 1,366.552 | 1,188.400 | -13.0% |  |
| dense | swiglu | 8 | 6,912 | 13.463 | 16.901 | +25.5% |  |
| head | head_raw | 1 | 200,058 | 274.265 | 274.660 | +0.1% |  |
| head | head_raw | 2 | 200,058 | 275.041 | 275.460 | +0.2% |  |
| head | head_raw | 3 | 200,058 | 275.646 | 276.066 | +0.2% |  |
| head | head_raw | 4 | 200,058 | 276.282 | 276.657 | +0.1% |  |
| head | head_raw | 5 | 200,058 | 276.876 | 277.173 | +0.1% |  |
| head | head_raw | 6 | 200,058 | 277.391 | 277.690 | +0.1% |  |
| head | head_raw | 7 | 200,058 | 277.897 | 278.176 | +0.1% |  |
| head | head_raw | 8 | 200,058 | 278.350 | 278.609 | +0.1% |  |
| head | head | 1 | 200,058 | 274.358 | 274.754 | +0.1% |  |
| head | head | 2 | 200,058 | 275.075 | 275.547 | +0.2% |  |
| head | head | 3 | 200,058 | 275.719 | 276.165 | +0.2% |  |
| head | head | 4 | 200,058 | 276.349 | 276.782 | +0.2% |  |
| head | head | 5 | 200,058 | 276.935 | 277.236 | +0.1% |  |
| head | head | 6 | 200,058 | 277.508 | 277.757 | +0.1% |  |
| head | head | 7 | 200,058 | 277.911 | 278.180 | +0.1% |  |
| head | head | 8 | 200,058 | 278.358 | 278.656 | +0.1% |  |
| mix | mix | 1 | 1 | 1.820 | 1.957 | +7.5% |  |
| mix | mix | 8 | 1 | 2.076 | 2.211 | +6.5% |  |
| mix | mix | 1 | 4 | 2.215 | 2.724 | +23.0% |  |
| mix | mix | 8 | 4 | 2.447 | 2.976 | +21.6% |  |
| moe | nvfp4 | 1 | 8 | 14.325 | 13.601 | -5.0% |  |
| moe | nvfp4 | 2 | 15 | 24.798 | 22.861 | -7.8% |  |
| moe | nvfp4 | 3 | 22 | 40.835 | 37.980 | -7.0% |  |
| moe | nvfp4 | 4 | 29 | 78.996 | 78.596 | -0.5% |  |
| moe | nvfp4 | 5 | 35 | 100.028 | 100.855 | +0.8% |  |
| moe | nvfp4 | 6 | 39 | 111.657 | 112.951 | +1.2% |  |
| moe | nvfp4 | 7 | 44 | 125.229 | 127.140 | +1.5% |  |
| moe | nvfp4 | 8 | 49 | 138.607 | 140.883 | +1.6% |  |
| moe | nvfp4 | 8 | 8 | 31.573 | 27.511 | -12.9% |  |
| moe | nvfp4 | 8 | 64 | 177.537 | 179.666 | +1.2% |  |
| moe | mxfp8 | 1 | 8 | 27.436 | 17.155 | -37.5% |  |
| moe | mxfp8 | 2 | 16 | 80.072 | 80.074 | +0.0% |  |
| moe | mxfp8 | 3 | 23 | 118.632 | 118.680 | +0.0% |  |
| moe | mxfp8 | 4 | 30 | 152.728 | 153.205 | +0.3% |  |
| moe | mxfp8 | 5 | 33 | 167.429 | 168.389 | +0.6% |  |
| moe | mxfp8 | 6 | 38 | 191.588 | 193.183 | +0.8% |  |
| moe | mxfp8 | 7 | 41 | 206.165 | 208.686 | +1.2% |  |
| moe | mxfp8 | 8 | 46 | 230.798 | 233.264 | +1.1% |  |
| moe | mxfp8 | 8 | 8 | 45.331 | 37.676 | -16.9% |  |
| moe | mxfp8 | 8 | 64 | 317.422 | 319.654 | +0.7% |  |
| norm | gates | 1 | 1 | 6.460 | 6.494 | +0.5% |  |
| norm | gates | 1 | 3 | 7.477 | 7.224 | -3.4% |  |
| norm | gates | 4 | 1 | 8.006 | 8.010 | +0.1% |  |
| norm | gates | 4 | 3 | 9.796 | 9.559 | -2.4% |  |
| norm | gates | 8 | 1 | 10.043 | 10.052 | +0.1% |  |
| norm | gates | 8 | 3 | 13.685 | 13.380 | -2.2% |  |
| pattn | ring | 64 | 0 | 24.804 | 25.776 | +3.9% |  |
| pattn | ring | 256 | 0 | 53.484 | 48.500 | -9.3% |  |
| pattn | ring | 1,024 | 0 | 210.368 | 179.168 | -14.8% |  |
| pattn | ring | 64 | 8,191 | 156.312 | 125.360 | -19.8% |  |
| pattn | ring | 256 | 8,191 | 160.180 | 129.608 | -19.1% |  |
| pattn | ring | 1,024 | 8,191 | 370.048 | 282.096 | -23.8% |  |
| pattn | full | 64 | 0 | 25.280 | 25.824 | +2.2% |  |
| pattn | full | 256 | 0 | 53.596 | 48.704 | -9.1% |  |
| pattn | full | 1,024 | 0 | 211.628 | 179.692 | -15.1% |  |
| pattn | full | 64 | 8,191 | 506.200 | 475.288 | -6.1% |  |
| pattn | full | 256 | 8,191 | 520.080 | 489.020 | -6.0% |  |
| pattn | full | 1,024 | 8,191 | 1,177.200 | 1,124.068 | -4.5% |  |
| pdense | proj | 64 | 8,600 | 29.085 | 28.174 | -3.1% |  |
| pdense | proj | 64 | 8,664 | 29.175 | 28.488 | -2.4% |  |
| pdense | conv | 64 | 2,304 | 17.712 | 16.307 | -7.9% |  |
| pdense | proj | 512 | 8,600 | 129.685 | 129.519 | -0.1% |  |
| pdense | proj | 512 | 8,664 | 131.953 | 129.959 | -1.5% |  |
| pdense | conv | 512 | 2,304 | 56.101 | 48.795 | -13.0% |  |
| pdense | proj | 1,024 | 8,600 | 242.954 | 221.859 | -8.7% |  |
| pdense | proj | 1,024 | 8,664 | 246.481 | 236.630 | -4.0% |  |
| pdense | conv | 1,024 | 2,304 | 98.009 | 95.284 | -2.8% |  |
| pgate | route | 64 | 128 | 14.543 | 7.930 | -45.5% |  |
| pgate | gates | 64 | 1 | 16.684 | 16.592 | -0.6% |  |
| pgate | gates | 64 | 3 | 19.766 | 19.330 | -2.2% |  |
| pgate | route | 512 | 128 | 15.096 | 11.928 | -21.0% |  |
| pgate | gates | 512 | 1 | 25.018 | 27.093 | +8.3% |  |
| pgate | gates | 512 | 3 | 55.092 | 61.392 | +11.4% |  |
| pgate | route | 1,024 | 128 | 17.712 | 19.225 | +8.5% |  |
| pgate | gates | 1,024 | 1 | 40.506 | 44.733 | +10.4% |  |
| pgate | gates | 1,024 | 3 | 134.403 | 142.431 | +6.0% |  |
| pick | top16 | 7 | 200,058 | 24.301 | 21.156 | -12.9% |  |
| pick | path | 7 | 16 | 9.554 | 10.029 | +5.0% |  |
| pmoe | nvfp4 | 64 | 128 | 445.320 | 443.072 | -0.5% |  |
| pmoe | nvfp4 | 256 | 128 | 468.704 | 491.236 | +4.8% |  |
| pmoe | nvfp4 | 512 | 128 | 687.416 | 841.916 | +22.5% |  |
| pmoe | nvfp4 | 1,024 | 128 | 1,059.544 | 1,148.792 | +8.4% |  |
| pmoe | mxfp8 | 64 | 125 | 640.680 | 630.096 | -1.7% |  |
| pmoe | mxfp8 | 256 | 128 | 662.252 | 668.284 | +0.9% |  |
| pmoe | mxfp8 | 512 | 128 | 725.308 | 931.520 | +28.4% |  |
| pmoe | mxfp8 | 1,024 | 128 | 1,079.696 | 1,163.788 | +7.8% |  |
| router | router | 1 | 128 | 4.882 | 3.212 | -34.2% | 3.021 |
| router | router | 2 | 128 | 5.068 | 3.275 | -35.4% | 3.084 |
| router | router | 3 | 128 | 5.003 | 3.318 | -33.7% | 3.149 |
| router | router | 4 | 128 | 5.022 | 3.404 | -32.2% | 3.276 |
| router | router | 5 | 128 | 5.071 | 3.536 | -30.3% | 3.402 |
| router | router | 6 | 128 | 5.131 | 3.657 | -28.7% | 3.470 |
| router | router | 7 | 128 | 5.174 | 3.727 | -28.0% | 3.595 |
| router | router | 8 | 128 | 5.196 | 3.789 | -27.1% | 3.657 |
| sample | flat | 8 | 200,058 | 1,752.072 | 1,021.760 | -41.7% |  |
| sample | sample | 8 | 200,058 | 276.988 | 54.528 | -80.3% |  |
| sample | sample | 1 | 200,058 | 181.972 | 57.580 | -68.4% |  |
| sample | sparse | 8 | 200,058 | 193.692 | 63.472 | -67.2% |  |
| sample | peaked | 8 | 200,058 | 192.212 | 59.920 | -68.8% |  |
| window | window | 8 | 0 | 2.116 | 2.101 | -0.7% | 2.107 |
| window | window | 8 | 32 | 3.387 | 3.146 | -7.1% | 3.120 |
| window | window | 8 | 128 | 6.214 | 5.461 | -12.1% | 5.579 |
| window | window | 8 | 512 | 15.764 | 13.683 | -13.2% | 13.877 |
| window | window | 8 | 1,024 | 28.024 | 24.163 | -13.8% | 24.532 |
| window | window | 8 | 2,048 | 54.206 | 47.103 | -13.1% | 47.323 |
| window | window | 8 | 65,001 | 54.409 | 47.653 | -12.4% | 48.125 |

### Token selection variants

This includes the two earlier Blood versions retained in the same harness. All variants scan 200,058 scores per row. Times are microseconds.

| Rows | CUDA release | Blood simple | Blood unrolled | CUDA tiled | Blood tiled |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.012 | 54.926 | 18.393 | 2.203 | 2.063 |
| 2 | 13.237 | 54.954 | 18.444 | 2.320 | 2.233 |
| 3 | 13.490 | 56.883 | 18.939 | 2.515 | 2.449 |
| 4 | 13.555 | 57.120 | 18.974 | 3.282 | 2.832 |
| 5 | 13.565 | 58.611 | 19.162 | 3.412 | 3.153 |
| 6 | 13.695 | 58.667 | 19.288 | 3.603 | 3.304 |
| 7 | 13.753 | 59.118 | 19.414 | 4.176 | 3.535 |
| 8 | 13.800 | 59.264 | 19.503 | 4.366 | 3.726 |

**TL;DR** The end-to-end result depends on which operations run and how often. Use the 50-request comparison to judge this workload and the individual timings to choose the next change.
