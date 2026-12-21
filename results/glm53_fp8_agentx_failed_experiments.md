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

## A new MoE down GEMM for decode batches

Not built: AITER's down GEMM already reads the experts' weights as fast as the new gate-up kernel does, so at most 0.1 to 0.2 ms of the 2.24 ms it takes per decode cycle at 8 requests is reachable.

| Distinct experts in a 48-row batch | AITER down GEMM (us) | AITER down read rate (TB/s) | New gate-up kernel read rate (TB/s) |
| ---: | ---: | ---: | ---: |
| 64 | 25.6 | 5.25 | 5.74 |
| 96 | 35.1 | 5.73 | 5.86 |
| 130 | 45.5 | 5.99 | 6.08 |
| 190 | 63.6 | 6.26 | 6.41 |

Kernel-level CUDA-graph replays over 8 layers of weights on one MI355X. A torch reduction over 16 GB reads at 5.0 to 5.3 TB/s on the same GPU.

Raw artifacts: `/data2/macui/glm53_fp8_stack/moe_tune/stair_48.log` and `gu_tune_1216.log` on `smci355-ccs-aus-m12-17`.

## Fixed cost of the monokernel's wide layer launch (retuning its projection GEMMs)

No single slow stage: the 75 us a KDA layer launch takes at 8 requests is six stages in sequence, each near what a standalone kernel costs. A sweep of the two projection GEMMs' tiles at 48 rows gains under 3 us a layer, 0.09 ms per decode cycle.

| Stage of the launch at 8 requests (48 rows) | us |
| --- | ---: |
| Launch, attention mHC read and gate | 8.9 |
| Previous MoE's all-reduce and mHC write-back | 7.4 to 8.5 |
| Input projection GEMM (52.6 MB of weights: 8.8 us to read) | 14.4 |
| KDA (conv, ring verify, gated norm) | 13.2 |
| Output projection GEMM (16.8 MB of weights: 2.8 us to read) | 10.0 |
| Cross-GPU reduce | 3.0 |
| FFN mHC seam, gate and norm | 8.8 |
| Router, top-8 and sort | 10.0 |

| Projection | Current tile (us, cumulative) | Best of the sweep (us) | Configurations tried |
| --- | ---: | ---: | ---: |
| Input, `Gemm(128, 128, 2, 4, 4, 64, 4)` | 23.1 | 21.1 with `Gemm(64, 128, 2, 4, 4, 64, 4)` | 36 |
| Output, `Gemm(64, 64, 2, 4, 4, 64, 6)` | 46.3 | 45.4 with `Gemm(64, 64, 2, 4, 2, 64, 6)` | 24 |

The whole launch takes 61.1 / 63.9 / 69.6 / 75.4 / 85.8 / 94.2 us at 3 / 4 / 6 / 8 / 12 / 16 requests. Monokernel layer bench on 4 MI355X, sgl-amd-mono#329 head, stages cut off one by one in a scratch copy.

Raw artifacts: `/tmp/macui_layer_bench_t1.log`, `macui_layer_split.log`, `macui_layer_cut.log`, `macui_sweep_inproj_8.log` and `macui_sweep_oproj_8.log` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## Fusing the DSA attention layers' launches inside verify

Not built: the monokernel already has a fully fused DSA layer launch (up to 16 rows), and at the context lengths AgentX serves it is no faster than SGLang's separate launches.

| One DSA layer for 2 requests (12 rows), MoE included | us |
| --- | ---: |
| SGLang's separate launches, as served at concurrency 16 | 232.8 |
| Monokernel fused launch, context position 2,047 | 175.3 |
| Monokernel fused launch, context position 150,000 | 226.6 |
| Monokernel fused launch, context position 600,000 | 258.0 |

At 8 requests each of the 11 DSA layers takes 189 us (16 SGLang launches of 140 us between two monokernel seam launches), 2.08 ms per decode cycle.

Raw artifacts: `agentx_c16_profile_fp8head_1217_m12` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m12-17`; the fused launch from the monokernel's layer timing bench at sgl-amd-mono#329 head.

## Draft top-1 token on vocab shards

Not built: at the draft's 8 rows the logits all-gather, cast and argmax take 29.8 us a step, and the shard exchange would save at most about 8 us of it, under 0.04 ms per decode cycle. It would also apply only with rejection sampling off.

Raw artifacts: `agentx_c16_profile_fp8head_1217_m12` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m12-17`.

## INT8 draft LM head

Not built: it was a fix for an acceptance loss of the FP8 draft LM head that three GSM8K passes per variant did not show.

| Draft LM head | Acceptance length, passes 1 / 2 / 3 | GSM8K score, passes 1 / 2 / 3 |
| --- | --- | --- |
| BF16 | 3.84 / 3.82 / 3.73 | 97.57% / 97.04% / 97.50% |
| FP8 | 3.83 / 3.78 / 3.83 | 97.12% / 97.57% / 97.27% |

Acceptance length is weighted by the number of running requests. On the checkpoint's LM-head weights the logit error is 3.5% of the logit spread for FP8 weights and activations and 0.9% for INT8 weights with BF16 activations.

Raw artifacts: `gsm8k_head3_bf16_1217` and `gsm8k_head3_fp8_1217` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m12-17`.

## Folding the MoE activation quantizations into the gate-up kernel

Slower than the two separate quant launches it removes. The 94 quant launches of a decode cycle cost 4.4 us each (0.415 ms at 8 requests), close to the launch floor. A prototype gate-up kernel that writes the intermediate already quantized needs a row's whole 128-column group in one workgroup, which brings back the step at every multiple of 64 distinct experts; quantizing the input in registers as well adds the conversion of every activation in every wave.

| Distinct experts, 48 rows | Quant + gate-up + quant, three launches (us) | Output quant inside (us) | Both quants inside (us) |
| ---: | ---: | ---: | ---: |
| 33 | 36.7 | 40.3 | 60.3 |
| 64 | 52.7 | 78.7 | 93.2 |
| 96 | 74.1 | 83.3 | 96.3 |
| 130 | 94.2 | 112.9 | 135.3 |
| 190 | 128.5 | 132.1 | 153.6 |

Kernel-level CUDA-graph replays over 8 layers of weights on one MI355X; 12 and 72 rows show the same order. With the output quant inside, 99.9% of the FP8 bytes equal AITER's.

Raw artifacts: `/sgl-workspace/agentx-runtime/gu_proto/gateup_q.hip` and `gu_bench_q.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## A prefill MoE gate-up kernel built like the decode one (one wave per row block and column strip, no LDS)

Two to four times slower than AITER's gate-up at prefill sizes. Prefill steps are 20.3% of served time at concurrency 16 and the MoE gate-up 2.9% of it, but the decode kernel's design does not carry over: with thousands of rows every one of the 32 column strips streams the rows' activations again, and widening a wave to more rows makes it worse.

| Tokens (all 289 experts active) | AITER gate-up (us) | Prototype, 64 rows a wave (us) | Prototype, 256 rows a wave (us) |
| ---: | ---: | ---: | ---: |
| 4,096 | 449.8 | 857.6 | 1,259.6 |
| 8,192 | 687.2 | 1,645.2 | 2,365.8 |
| 16,384 | 1,202.9 | 3,175.6 | 4,483.5 |

Kernel-level CUDA-graph replays over 8 layers of weights on one MI355X; the prototype's output matches AITER's to 1e-5. AITER's gate-up is 215.9 / 379.4 / 448.4 / 688.3 / 939.4 / 1,203.7 us at 1,024 / 2,560 / 4,096 / 8,192 / 12,288 / 16,384 tokens: about 200 us to read the experts' weights and 61.5 us per 1,000 tokens.

Not tried: a kernel with large tiles shared through LDS (8 waves, weights and activations each read once per tile), the design ROCm/aiter#8756 uses. That PR does not apply here: it covers per-rank intermediate 1024 and needs power-of-two weight scales, which this checkpoint does not have. Reading everything once and running the FP8 MFMA at its peak would take about 390 us at 8,192 tokens, so a perfect kernel is worth at most 1.2% of served time.

Raw artifacts: `/sgl-workspace/agentx-runtime/gu_proto/gateup_pf.hip` and `gu_bench_pf.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`; the time split from `agentx_c16_profile_fp8head_1217_m12` under `/data2/macui/glm53_fp8_stack`.

## Reading an expert's weights once per workgroup in the prefill down GEMM

Twice as slow. In the variant, the first wave of an expert in a workgroup loads each 16-column weight tile and leaves it in LDS for the other waves of that expert, with one barrier a tile; the output is bit-identical. The weight read it saves is a small part of the kernel, and the 64 barriers a wave cost more.

| Tokens (all 289 experts active) | Workgroups holding one expert | AITER down (us) | In-tree down GEMM (us) | Weights once per workgroup (us) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 9% | 368.0 | 248.8 | 494.2 |
| 8,192 | 48% | 697.4 | 402.4 | 847.7 |
| 12,288 | 57% | 1,014.0 | 554.6 | 1,189.5 |
| 16,384 | 65% | 1,335.0 | 687.3 | 1,474.2 |

Kernel-level CUDA-graph replays over 8 layers of weights on one MI355X, GEMM only (the per-token reduce is the same for both). Earlier ablations of the in-tree kernel at 16,384 tokens: without stores 590 to 640 us, without stores and without the weight stream 540 us, so the stream is 50 to 100 us; a wave taking two blocks of one expert with one read of the weights was no faster either.

Raw artifacts: `/sgl-workspace/agentx-runtime/down_share/down_share.hip` and `down_share_bench.py`, and `/sgl-workspace/agentx-runtime/down_proto`, in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## AITER's custom all-reduce instead of RCCL above 64 MiB (`AITER_CUSTOM_AR_MAX_SIZE=134217728`)

3% faster at the sizes it changes, under 0.1% of served time. Prefill chunks above 8,192 tokens all-reduce more than AITER's 64 MiB cap and go to RCCL; both move about 100 GiB/s per GPU.

| Tokens (BF16 [tokens, 4096], TP4) | MiB | RCCL (us) | AITER custom all-reduce (us) |
| ---: | ---: | ---: | ---: |
| 8,192 | 64 | - | 613 |
| 8,193 | 64 | 642 | 615 |
| 10,240 | 80 | 797 | 765 |
| 12,288 | 96 | 949 | 918 |
| 16,384 | 128 | 1,257 | 1,222 |

Eager all-reduce of the TP group on 4 MI355X, mean of 30 calls.

Raw artifacts: `/tmp/macui_argmax_tests/bench_ar.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## Stopping the prefill sparse-attention kernel (#41615) from re-reading keys

Nothing to gain: on real traffic the re-reads already hit cache. Every query row gathers its own 2,051 keys of 512 bytes (about 16 GB for a 16,384-token chunk), but the rows of a chunk draw them from 16,000 to 49,000 distinct keys (8 to 25 MB), and a tile of 16 neighbouring rows shares each key 3 to 8 times. With every key in cache the kernel takes the same time, so the time is the dot products and the softmax, not the gather.

| Chunk (real top-k index lists, 16 heads) | Distinct keys | As served (ms) | Rows in 8 contiguous ranges (ms) | Rows in random order (ms) | Every key in a 2 MB cache (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 tokens, context to 16,640 | 16,384 | 1.844 | 1.860 | 1.859 | 1.852 |
| 16,384 tokens, context to 33,024 | 32,768 | 2.055 | 1.880 | 1.950 | 1.848 |
| 16,384 tokens, context to 65,792 | 16,384 | 1.970 | 1.864 | 1.867 | 1.856 |

With random keys over a 300,000-token context instead (no sharing between rows) a 12,288-token chunk takes 1.859 ms, and 1.417 ms with every key in cache: 24% is the most a kernel that reads each key once could save, 0.4% of served time.

Kernel timed alone on one MI355X on index lists dumped from the first large prefill chunks of an AgentX concurrency 16 warm-up; outputs are identical in every row order.

Raw artifacts: `/data2/macui/glm53_fp8_stack/smla_idx_1217` (40 index lists) on `smci355-ccs-aus-m12-17`; `/tmp/macui_argmax_tests/bench_smla.py` and `bench_smla_real.py` in the `macui-glm53-fp8-agentx` container.

## AITER tuned GEMM for the target's BF16 LM head (#47485)

No difference: for this LM head AITER's tuned GEMM runs the same hipBLASLt kernel as `torch`, and that kernel is already at the weight-read bound (317 MB a rank, about 53 us).

| Verify rows | torch (us) | AITER tuned GEMM (us) |
| ---: | ---: | ---: |
| 6 | 61.8 | 61.8 |
| 24 | 63.7 | 63.8 |
| 48 | 63.4 | 63.5 |
| 96 | 66.6 | 66.6 |

One rank's shard, `[rows, 4096] x [38720, 4096]` BF16, CUDA-graph replays over 4 copies of the weights on one MI355X.

## In-tree index scoring kernel for decode and MTP-verify rows (#47897)

Does not take this model's verify calls: it serves calls without a work table, and GLM-5.3-Flash's verify passes the grouped work table of #53959, which is the same optimization for this path. Index scoring here is already 11.4 us a DSA layer at 8 requests (0.125 ms of the 14.2 ms decode cycle); the PR's baseline is 272 to 310 us on GLM-5.2's unpooled index.

Raw artifacts: `agentx_c16_profile_fp8head_1217_m12` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m12-17`.

## KV window with the page bounds scanned off the index list every layer

Gave back in serving what it saved in the kernel. The prefill sparse-attention kernel reads a KV pool above 2 GiB through a window below 2 GiB (kept, in #41615); this first version found the window's first and last page by scanning the `[rows, 2051]` index list in every DSA layer.

| Prefill steps of 8,193-16,384 tokens, per 1,000 tokens | Whole pool | Window, bounds scanned every layer |
| --- | ---: | ---: |
| Sparse-attention kernel (ms) | 2.455 | 1.745 |
| Step wall time (ms) | 25.93 | 25.90 |

The scan costs two reductions over the index list and two host syncs a layer. The kept version reads the bounds once per forward from the batch's page table: kernel 1.763 ms per 1,000 tokens with the launch count back at the whole-pool level.

AgentX concurrency 16 profiles on GPUs 0-3 of `smci355-ccs-aus-m12-17`. Raw artifacts: `agentx_c16_profile_fp8head_1217_m12` (whole pool), `agentx_c16_profile_kvwin_1217_m12` (scanned), `agentx_c16_profile_kvwin2_1217_m12` (kept) under `/data2/macui/glm53_fp8_stack`.

## KV window for the decode-size sparse-attention kernels

Nothing to gain: at decode and verify row counts the kernels take the same time on a pool below 2 GiB and on the 8.39 GiB serving pool, so the 2 GiB lowering that slows long prefill does not cost them anything.

| Rows | Split-K decode, pool below 2 GiB (us) | Split-K decode, 8.39 GiB pool (us) | BF16-dot draft call, below 2 GiB (us) | BF16-dot draft call, 8.39 GiB (us) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60.2 | 60.3 | 75.3 | 73.9 |
| 8 | 60.7 | 60.9 | 74.7 | 74.5 |
| 48 | 60.7 | 60.7 | 75.1 | 75.6 |
| 96 | 60.4 | 60.6 | 76.9 | 76.3 |

Eager calls on one MI355X (launch overhead included), FP8 KV, 16 heads, real 2,051-wide index rows. Prefill index scoring is not exposed either: it reads a gathered prefix buffer, not the pool.

Raw artifacts: `/tmp/macui_argmax_tests/bench_dec_pool.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## Lighter all-gather for the index top-k rows shared across ranks (#52764)

Nothing to gain: the 16.5–35 us the all-gather shows per DSA layer is time spent waiting for the slowest rank's scoring and top-k, not the gather.

| At 8 requests, per DSA layer (us) | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
| --- | ---: | ---: | ---: | ---: |
| Scoring | 13.5 | 14.1 | 8.1 | 9.5 |
| Top-k | 26.1 | 27.5 | 15.4 | 18.0 |
| All-gather, waiting included | 18.5 | 16.5 | 34.7 | 30.5 |
| Sum | 58.1 | 58.0 | 58.2 | 58.0 |

Matched across the four rank traces (198 layer launches of 18 verify steps), the all-gather on the last rank to arrive takes 6.3 us (median 6.3, p10 6.1, p90 6.7), in line with the 5.5 us #52764 measured standalone. The time went to the slowest rank's top-k instead, which the split-row top-k for K-pool rows addresses.

AgentX concurrency 16 profile on GPUs 0-3 of `smci355-ccs-aus-m12-17`. Raw artifacts: `agentx_c16_profile_kvwin2_1217_m12/torch_profile` under `/data2/macui/glm53_fp8_stack`.

## Split count of the verify sparse-attention kernel

Nothing to gain: the split count the served entry picks is as fast as the best fixed one at every verify size.

| Requests (6 rows each) | Served entry (us) | Best fixed split count (us) | Other split counts (us) |
| ---: | ---: | ---: | --- |
| 2 | 17.7 | 17.3 with 32 | 55.1 / 41.5 / 27.4 / 20.8 / 17.6 with 1 / 2 / 4 / 8 / 16 |
| 4 | 23.0 | 22.7 with 8 | 56.4 / 43.2 / 29.3 / 28.0 / 26.5 with 1 / 2 / 4 / 16 / 32 |
| 8 | 32.2 | 32.1 with 4 | 57.5 / 45.4 / 38.0 / 40.8 / 45.0 with 1 / 2 / 8 / 16 / 32 |
| 12 | 35.1 | 41.0 with 8 | 57.7 / 47.8 / 42.9 / 52.6 / 60.1 with 1 / 2 / 4 / 16 / 32 |
| 16 | 37.2 | 50.1 with 2 | 58.1 / 55.2 / 55.6 / 64.9 / 75.8 with 1 / 4 / 8 / 16 / 32 |

Split-K launch plus its reduce, replayed from a CUDA graph on one MI355X: FP8 KV, 8.39 GiB pool, 16 heads, real 2,051-wide index rows.

Raw artifacts: `/tmp/macui_argmax_tests/bench_dec_splits.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## Tile width of the KDA state fold after verify (`KDA_FOLD_BLOCK_V`)

At most 7 us per decode cycle: the fold takes 87 us at 8 requests in serving (about 10 us a request) and already moves its state at about 4 TB/s, so a wider tile than the NVIDIA-tuned 8 barely helps.

| Requests | Tile 8 (us) | Tile 16 (us) | Tile 32 (us) | Tile 64 (us) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 14.9 | 14.8 | 16.6 | 16.9 |
| 4 | 39.4 | 36.6 | 35.2 | 40.6 |
| 8 | 72.5 | 65.1 | 66.5 | 70.5 |
| 12 | 99.6 | 92.3 | 90.0 | 86.8 |
| 16 | 136.2 | 124.9 | 124.2 | 129.9 |

All 34 KDA layers in one launch replayed from a CUDA graph on one MI355X: 16 value heads, 64 x 128 fp32 state per head, 2 to 6 accepted tokens per request; every tile width gives the same bits.

Raw artifacts: `/tmp/macui_argmax_tests/bench_fold.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`; serving times from `agentx_c16_profile_topksplit_1217_m12` under `/data2/macui/glm53_fp8_stack`.

## One GEMM for the two projections of the hidden state in a DSA layer ([q_a | kv_a] with the indexer's [wk | gate | head weights])

No gain: a merged kernel takes as long as the two launches it replaces.

| Verify rows | Today: AITER BF16 GEMM + hipBLASLt (us) | One merged kernel, 2,048 BF16 + 288 FP32 columns (us) |
| ---: | ---: | ---: |
| 48 | 7.6 + 8.4 = 16.0 | 16.0 |

The merged kernel is a Triton GEMM over 4,096 input features with fp32 accumulation, best of 27 tile and warp settings (11.2 / 14.1 / 20.5 us at 12 / 24 / 96 rows). AITER's tuned GEMM does the 2,048 BF16 columns alone in 7.6 us, and it cannot write the indexer's FP32 columns. Today's times are from the served concurrency 16 profile; the merged kernel is replayed from a CUDA graph on one MI355X.

The same prototype for the two projections of the query latent (attention `q_b` and the indexer's `wq_b`, 4,096 BF16 columns each) takes 10.7 us against 7.8 + 7.6 = 15.4 us today, 4.7 us a layer or 0.05 ms per decode cycle; not built into the model.

Raw artifacts: `/tmp/macui_argmax_tests/bench_xproj.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`; serving times from `agentx_c16_profile_topksplit_1217_m12` under `/data2/macui/glm53_fp8_stack`.

## One kernel for the sparse-attention reduce and the value absorb that follows it

No gain: a fused kernel is slower than the two launches at every verify size up to 12 requests.

| Verify rows (splits) | Reduce + absorb, two launches (us) | One fused kernel (us) |
| ---: | ---: | ---: |
| 8 (16) | 12.2 | 12.7 |
| 12 (16) | 11.9 | 12.7 |
| 24 (8) | 12.1 | 13.1 |
| 48 (4) | 12.6 | 13.5 |
| 72 (8) | 17.5 | 26.8 |
| 96 (2) | 15.6 | 10.8 |

Every absorb block has to combine the split partials itself, so the fused kernel reads them once per output block where the reduce reads them once. Best of 24 tile and warp settings, replayed from a CUDA graph on one MI355X: 16 heads, 512-wide attention output, 256-wide value head.

Raw artifacts: `/tmp/macui_argmax_tests/bench_reduce_absorb.py` in the `macui-glm53-fp8-agentx` container on `smci355-ccs-aus-m12-17`.

## Shortest-prefill-first scheduling (`--schedule-policy shortest-prefill-first`)

Not adopted: about +2.6 P90 interactivity at equal load, inside run-to-run spread. On the current stack it scores 247 to 253 only because it lightens the first 10 minutes of the measured hour.

| AgentX concurrency 16, 3,600 s, m15-21, one run each | First-come-first-served | Shortest-prefill-first |
| --- | ---: | ---: |
| Stack as of #58902: P90 interactivity (tok/s/user) | 219.7 | 222.3 |
| Stack as of #58902: requests started in the first 10 min | 481 | 484 |
| Current stack: P90 interactivity (tok/s/user) | 233.5, 234.9 | 252.8, 247.4 |
| Current stack: requests started in the first 10 min | 485, 485 | 402, 402 |
| Current stack: ITL P90 in the last three 10-min windows (ms) | 4.19 / 3.51 / 3.40 | 4.36 / 3.86 / 3.55 |
| Current stack: requests served, tok/s per GPU | 2,840, 28,692 | 2,816, 28,456 |

With the flag on the current stack the warmup phase leaves the conversations at other turns, so the measured hour opens with 83 fewer requests; both flag runs show the same arrivals. Where the arrivals match, the flag is 4 to 10% worse. The run script now rejects such a run (`--compare-to`, `utilities/agentx_arrivals.py`).

Raw artifacts: `agentx_c16_cand_1216_m15`, `agentx_c16_pr58902_spf_1218_m15`, `agentx_c16_stack_1218_m15`, `agentx_c16_stack_oldmono_1218_m15`, `agentx_c16_stack_spf_1218_m15` and `agentx_c16_stack_spf2_1218_m15` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m15-21`.

## FP8 draft LM head (#52765) at TP8

The draft's FP8 LM head runs on AITER's pre-shuffled FP8 GEMM, which accepts only output widths that are multiples of 64. The TP4 vocabulary shard is 38,720 rows (605 x 64); the TP8 shard is 19,360 (302.5 x 64), and draft graph capture fails with `gemm_a8w8_bpreshuffle failed for shape M=32, N=19360, K=4096 ... This GEMM is not supported!`.

| FP8 pre-shuffled GEMM, K = 4,096, M = 1 / 32 / 64, MI355X | Output width | Result |
| --- | ---: | --- |
| TP4 shard | 38,720 | runs, max relative error 0.003 |
| TP8 shard | 19,360 | rejected |
| TP8 shard padded to the next multiple of 64 | 19,392 | runs, max relative error 0.003 |

At TP8 the draft keeps the bf16 head (the TP8 recipe branch gates the FP8 head on the width). Padding the shard to 19,392 rows is not built or measured.

Raw artifacts: `agentx_c16_tp8_smoke_preload_1221_m12` under `/data2/macui/glm53_fp8_stack` on `smci355-ccs-aus-m12-17`.
