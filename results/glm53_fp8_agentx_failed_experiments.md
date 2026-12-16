# GLM-5.3-Flash FP8 AgentX — MI355X TP4 — tried and failed horribly

Do not retry.

## Unquantised quick all-reduce for prefill (`ROCM_QUICK_REDUCE_QUANTIZATION=FP`)

Slower than RCCL in both modes. ms of all-reduce per 16,384-token prefill chunk (94 launches), same procedure as the EXTEND table in `glm53_fp8_agentx_c16_profile.md`.

| All-reduce | Host | Short context | Long context |
| --- | --- | ---: | ---: |
| RCCL `ncclDevKernel_Generic_1` (current) | m12-17 | 120.3 | 118.9 |
| Quick all-reduce, BF16 kernels (`ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0`) | m12-17 | 126.7 | 125.7 |
| RCCL `ncclDevKernel_Generic_1` (current) | m15-21 | 119.4 | 120.6 |
| Quick all-reduce, FP16 kernels (`ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=1`) | m15-21 | 128.8 | 128.4 |

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono_qrfp` on `smci355-ccs-aus-m12-17`; `agentx_c16_prefill_mono_m15` and `agentx_c16_prefill_mono_qrfp16_m15` on `smci355-ccs-aus-m15-21`.

## Prefill indexer row split across TP ranks (port of #43619, `SGLANG_DSA_INDEXER_ROW_SPLIT_MIN_ELEMS=134217728`)

Faster per chunk at long context, no gain on AgentX. Ported as stack commit `2278e9f6b4` and reverted.

| 16,384-token prefill chunk, GPU-busy ms, m15-21 | Split off | Split on |
| --- | ---: | ---: |
| about 36K tokens of context | 392.8 | 390.0 |
| about 260K | 469.1 | 408.2 |
| about 600K | 578.4 | 440.1 |

| AgentX concurrency 16, 3,600 s, m15-21, one run each | Split off | Split on |
| --- | ---: | ---: |
| TTFT P90 (s) | 0.643 | 0.644 |
| TTFT mean (s) | 0.304 | 0.330 |
| P90 interactivity (tok/s/user) | 210.8 | 205.6 |
| ITL P90 (ms) | 4.74 | 4.86 |
| Total tok/s per GPU | 28,502 | 28,402 |

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono_rowsplit_m15`, `agentx_c16_e2e_mono_split_m15` and `agentx_c16_e2e_mono_m15` on `smci355-ccs-aus-m15-21`.

## Packed BF16 mHC pre GEMM (mHC part of #48303) on block FP8

The kernel is 30% faster, no gain on AgentX. Ported as stack commit `7d4d29f966` and reverted. The causal-conv tile of #48303 was not ported: against the current default tile it measures -3.7% at 6,144 channels x 16,384 tokens and +2.0% at 3,072 x 24,576.

| 16,384-token prefill chunk, GPU-busy ms, m15-21 | FP32 weight | Packed BF16 weight |
| --- | ---: | ---: |
| `mhc_pre_gemm_sqrsum_kernel` (90 launches) | 14.3 | 10.0 |
| Whole chunk, about 27K tokens of context | 390.0 | 386.0 |

| AgentX concurrency 16, 3,600 s, m15-21, one run each | FP32 weight | Packed BF16 weight |
| --- | ---: | ---: |
| TTFT P90 (s) | 0.643 | 0.628 |
| TTFT mean (s) | 0.304 | 0.297 |
| P90 interactivity (tok/s/user) | 210.8 | 206.7 |
| ITL P90 (ms) | 4.74 | 4.84 |
| Total tok/s per GPU | 28,502 | 28,538 |

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono_mhc_m15`, `agentx_c16_e2e_mono_mhc_m15` and `agentx_c16_e2e_mono_m15` on `smci355-ccs-aus-m15-21`.

## Tuned BF16 GEMM rows for prefill shapes (in-tree AITER rows)

hipBLASLt's default pick is within 5% of the best tuned kernel at the tuned size, and a row reused at a nearby size is slower. Best case 1.1 ms of a 405 ms 16,384-token chunk. No rows added, no code changed.

| KDA input projection `[M, 4096] x [6416, 4096]`, us per GEMM, m15-21 | Default | Tuned rows (2,048 / 4,096 / 8,192 / 16,384) |
| --- | ---: | ---: |
| M = 2,048 | 91.8 | 87.4 |
| M = 2,560 | 113.7 | 138.4 |
| M = 8,192 | 335.1 | 324.0 |
| M = 12,288 | 442.9 | 481.0 |
| M = 16,384 | 649.4 | 616.4 |

The KDA output projection `[M, 2048] x [4096, 2048]` and the query projection `[M, 1536] x [4096, 1536]` change by -5.9% to +13.9% and -4.3% to +12.3% over the same sizes.

Raw artifacts: `/data2/macui/glm53_fp8_stack/bf16_gemm_tune_m15` on `smci355-ccs-aus-m15-21`.

## Prefill-decode interval (`--prefill-decode-interval 4`)

Spaces prefill batches out but does not move P90: a request that is decoding through a burst of arrivals still waits behind every prefill in it. The run with interval 8 was stopped after this result.

| AgentX concurrency 16, 3,600 s, m15-21, one run each | Interval 0 | Interval 4 |
| --- | ---: | ---: |
| P90 interactivity (tok/s/user) | 210.8 | 207.7 |
| ITL P90 (ms) | 4.74 | 4.82 |
| TTFT P90 (s) | 0.643 | 0.650 |
| Decode time lost behind prefill, all requests | 11.2% | 11.6% |
| Decode time lost behind prefill, P90 request | 25% | 24% |
| Total tok/s per GPU | 28,502 | 28,533 |

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_e2e_mono_pdi4_m15` and `agentx_c16_e2e_mono_m15` on `smci355-ccs-aus-m15-21`.

## EAGLE post-verify CUDA graphs on ROCm (`SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH` and four verify glue switches)

A graph replay launches the same kernels: the decode cycle on the GPU is unchanged and 5 to 6 of about 815 launches go away. Capturing on ROCm needed the three RCCL broadcasts of the verify result replaced by one AITER all-gather, since RCCL does not capture in a HIP graph. Code reverted.

| Decode cycle on the GPU (draft start to next draft start), median, profiler on | Switches off, m12-17 (ms) | Switches on, m15-21 (ms) | Launches off | Launches on |
| --- | ---: | ---: | ---: | ---: |
| 1 request | 8.69 | 8.74 | 1,187 | 1,182 |
| 4 requests | 11.64 | 11.72 | 776 | 770 |
| 6 requests | 13.67 | 13.69 | 820 | 814 |
| 8 requests | 15.35 | 15.36 | 820 | 814 |
| 10 requests | 16.92 | 16.88 | 813 | 807 |

Switches on: `SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH`, `SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST`, `SGLANG_OPT_SPEC_RELAY_IN_PLACE`, `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS`, `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH`; the graphs were captured on all four ranks for 1 to 14 requests.

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_profile_mono_glue2_m15` and `agentx_c16_profile_mono_glue_m15` (first attempt, failed at capture) on `smci355-ccs-aus-m15-21`; `agentx_c16_profile_mono` on `smci355-ccs-aus-m12-17`.

## Work-balanced split of the verify index step across GPUs (by context length instead of request count)

Not built: the busiest GPU is set by the single longest request, which no assignment of whole requests can split. A best possible order of the batch removes 4 to 10 us of waiting per DSA layer, 0.04 to 0.10 ms per decode step.

| Requests in the verify step | Busiest GPU's context above the per-GPU mean, today (K tokens) | With the best possible order (K tokens) | Longest request alone (K tokens) | Wait removed per DSA layer (us) | Per decode step, 11 DSA layers (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 322.0 | 211.5 | 193.2 | 5.5 | 0.06 |
| 6 | 376.9 | 293.2 | 223.7 | 4.2 | 0.05 |
| 7 | 356.6 | 236.2 | 231.6 | 6.0 | 0.07 |
| 8 | 350.3 | 272.9 | 218.7 | 3.9 | 0.04 |
| 9 | 522.7 | 333.1 | 214.0 | 9.5 | 0.10 |

Contexts are a replay of the concurrency 16 run's request records (prompt plus tokens generated so far, requests in the order they started decoding, blocks of `ceil(N / 4)` requests a GPU as the split makes them). Microseconds use 0.05 us per 1,000 tokens: in the profile the last GPU reaches the index gather 15.6 us (7 requests) and 19.5 us (8 requests) after the GPUs' mean, and the gather itself takes 6.5 us.

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_e2e_mono` (request records) and `agentx_c16_profile_mono` (traces of all four ranks) on `smci355-ccs-aus-m12-17`.

## Whole bundle of #52766 (fewer launches per EAGLE step on ROCm) instead of the verify argmax alone

No gain over the per-GPU verify argmax alone. The bundle removes 24 launches per decode cycle, but the cycle is not shorter for it, and its key exchange through RCCL makes the verify tail slower than the argmax alone. Its draft sampling and draft-probability pieces only run with rejection sampling on, so they are inactive at the benchmark's simulated acceptance. Ported and reverted; the argmax alone stays on the stack.

| Requests in the decode cycle | GPU cycle, stack with the launch sort (ms) | Verify argmax alone (ms) | Whole bundle (ms) | Launches per cycle: before | Argmax alone | Whole bundle | Verify tail: before (us) | Argmax alone (us) | Whole bundle (us) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.48 | 11.53 | 11.64 | 734 | 733 | 710 | 299.9 | 239.3 | 248.8 |
| 6 | 13.22 | 13.08 | 13.13 | 736 | 735 | 712 | 323.4 | 239.5 | 248.2 |
| 8 | 15.14 | 15.00 | 15.06 | 736 | 735 | 712 | 348.9 | 241.0 | 249.0 |
| 10 | 16.61 | 16.41 | 16.49 | 729 | 728 | 705 | 376.8 | 245.1 | 255.7 |
| 12 | 17.63 | 17.50 | 17.51 | 732 | 731 | 708 | 402.7 | 243.9 | 257.0 |

GPU cycle is the median time from one draft's start to the next one's; the verify tail runs from the end of the last MoE GEMM to the verify commit kernel. One concurrency 16 profile run per column, monokernel on (sgl-amd-mono#329 with the launch sort), acceptance length 3.6.

Raw artifacts on `smci355-ccs-aus-m15-21` under `/data2/macui/glm53_fp8_stack`: `agentx_c16_profile_mono_sort_m15` (before), `agentx_c16_profile_mono_shard2_m15` (argmax alone), `agentx_c16_profile_bundle_1216_m15` (whole bundle).
