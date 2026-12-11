# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (FP8 stack on the 20261208 image)

ms/decode iteration (draft steps, VERIFY, draft extend) at a VERIFY batch of 9-10 requests, TP0 trace (n_iter=592), graphs-on, AgentX concurrency 16 measured phase, 1,376 back-to-back captures of 3 scheduler steps (`/start_profile`, CPU and GPU activities) taken 5 min to 15 min into the measured phase, `RM/glm53-flash-fp8-agentx-stack` `b50f9511f8` (upstream main `f0707d2d2e` plus #41615, #48806, #53959, #54755, #55165, #56111, #51128, #52764, #52765, #57120, with the draft `lm_head` kept in BF16) run from `/sgl-workspace/squidward` in `macui-glm53-fp8-agentx` on `smci355-ccs-aus-m12-17`, AITER `09497204a2`, FlyDSL 0.5.0, monokernel not enabled; `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_SIMULATE_ACC_LEN=3.6`, `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04`. MI355X image `rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208`, model `zai-org/GLM-5.3-Flash` snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e` (block-128 FP8, no `--quantization`), TP4 on GPUs 0-3, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, no HiCache.

The table values are GPU-busy time per iteration. A kernel record runs from dispatch to completion, so a kernel queued behind another is charged only the time after the previous completion; the rows sum to the GPU-busy time. An iteration is one GPU-side `scheduler.run_batch` window. The profiler keeps the kernel records of the last step of a capture, so each capture contributes one iteration. The run returned 740 chat requests with status 200, 0 other, and 0 scheduler exceptions.

## Lever ranking — excluding all-reduce and parity/faster rows

| Rank | Lever | MI355X ms | % of total | Work class |
| ---: | --- | ---: | ---: | --- |
| 1 | MoE gate-up (gemm1) | 5.46 | 31.3% | Kernel work |
| 2 | MoE down (gemm2) | 2.57 | 14.7% | Kernel work |
| 3 | MoE routing / sort | 0.92 | 5.3% | Memory / launch work |
| 4 | BF16 GEMM, AITER | 0.71 | 4.1% | Kernel work |
| 5 | BF16 GEMM, hipBLASLt | 0.71 | 4.0% | Kernel work |
| 6 | BF16 GEMM, Triton | 0.68 | 3.9% | Kernel work |
| 7 | mHC pre RMSNorm | 0.52 | 3.0% | Kernel work |
| 8 | KDA state/output | 0.48 | 2.7% | Kernel work |
| 9 | FP8 activation quant | 0.45 | 2.6% | Memory / launch work |
| 10 | Sparse MLA | 0.44 | 2.5% | Kernel work |
| 11 | mHC pre sqrsum | 0.40 | 2.3% | Kernel work |
| 12 | mHC post | 0.40 | 2.3% | Kernel work |
| 13 | DSA top-k | 0.36 | 2.1% | Kernel work |
| 14 | DSA MQA logits | 0.28 | 1.6% | Kernel work |
| 15 | Dense block-FP8 GEMM | 0.24 | 1.4% | Kernel work |

## Attention

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.44 | 2.5% | 32 |
| DSA top-k | `topk_mode_1::topk_main_kernel` | 0.36 | 2.1% | 12 |
| DSA MQA logits | Gluon `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`, this rank's requests only | 0.28 | 1.6% | 13 |
| DSA prep/store + misc | `_kpool_write_tail_and_maybe_compress_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, fused DSA metadata kernels, `_update_kpool_write_plan_kernel` | 0.24 | 1.4% | 34 |
| **Attention subtotal** | | **1.32** | **7.6%** | **91** |

## MoE

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm` (16-row blocks) with fused SiLU-and-mul | 5.46 | 31.3% | 47 |
| Down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm` (16-row blocks) with routed-weight multiply | 2.57 | 14.7% | 47 |
| Routing / sort | `opus_moe_sorting` (two phases per layer), `_router_gemv_split_k_kernel`, `_router_triton_kernel` | 0.92 | 5.3% | 180 |
| **MoE subtotal** | | **8.95** | **51.2%** | **274** |

In VERIFY the two stages together take 22.0 us per launch at 1 request (6 rows), 33.4 us at 2 requests, 53.8 us at 4 requests and 91.6 us at 9-11 requests (54-66 rows). Both stages run `kernel_moe_gemm` at every batch size; from 33 rows the block size comes from the row table of #57120.

## Dense GEMM

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.24 | 1.4% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x32x64` 34 launches, `MT16x16x1024` 16, `MT256x16x128` 5, others 3) | 0.71 | 4.0% | 58 |
| BF16 GEMM, AITER | `hgemm_bf16_t64x64x64x5` (34 launches), `hgemm_bf16_t32x32x128x5` (12), `hgemm_bf16_t16x32x128x6` (4) | 0.71 | 4.1% | 50 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (62 launches), `_batched_gemm_bf16_kernel` (32) | 0.68 | 3.9% | 94 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.45 | 2.6% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.22 | 1.2% | 51 |
| KDA state/output | `kda_verify_t6_v64_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.48 | 2.7% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 0.8% | 34 |
| KDA conv window | `_fused_conv_window_scatter_with_mask_kernel` | 0.01 | 0.1% | 2 |
| **Dense/KDA subtotal** | | **3.65** | **20.9%** | **443** |

## Communication and normalization

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| All-reduce | AITER custom all-reduce `lamportAllReduceTwoShotWaveSplit` | 1.03 | 5.9% | 106 |
| RCCL collectives | `ncclDevKernel_Generic_1` (3 launches at 1-2 requests, 14 once the indexer row split is active) | 0.37 | 2.1% | 14 |
| All-gather | AITER `allgather_vec` | 0.19 | 1.1% | 6 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.52 | 3.0% | 90 |
| mHC post | `mhc_post_kernel` | 0.40 | 2.3% | 90 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.40 | 2.3% | 90 |
| Other | PyTorch elementwise and index kernels, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, fused draft input norm | 0.65 | 3.7% | 135 |
| **Communication/norm subtotal** | | **3.56** | **20.3%** | **531** |
| **TOTAL** | | **17.48** | **100.0%** | **1,339** |
| Wall time of the iteration | | 17.57 | | |

The iteration splits into 1.41 ms of draft steps, 14.95 ms of VERIFY and 0.75 ms of draft extend.

Iteration time by VERIFY batch: 8.64 ms at 1 request (350 iterations), 10.11 ms at 2 (599), 12.61 ms at 4 (448), 17.57 ms at 9-10 (592), 18.87 ms at 11 (161). The two MoE GEMM stages take 2.00, 3.04, 4.79, 8.04 and 8.99 ms of it; the rest of the iteration takes 6.63 to 9.88 ms.

Decode batch sizes logged between the start of the measured phase and the last capture (1,275 TP0 decode log lines): 1 request 35.1%, 2 requests 22.0%, 3-4 requests 21.1%, 5-8 requests 13.1%, 9-16 requests 8.7%.

Raw artifacts are under `/data2/macui/glm53_fp8_stack/agentx_c16_profile5` on `smci355-ccs-aus-m12-17`: `torch_profile` holds the 5,504 trace files (1,376 captures, four ranks), `analysis` the per-iteration tables.

## Decode iteration with and without #57120

Two separate AgentX runs with the same command, not an interleaved A/B: the first column of each pair is the stack with AITER's default MoE kernels (`SGLANG_ROCM_MOE_DOWN_PREFILL=0` and AITER's stock `AITER_CONFIG_FMOE_SWIGLU_LIMIT` table, profiled 17:54-18:04 UTC with the same capture procedure), the second the stack above. Values are ms per decode iteration at the same VERIFY batch.

| Component | 9-10 requests, AITER default kernels | 9-10 requests, `b50f9511f8` | 1 request, AITER default kernels | 1 request, `b50f9511f8` |
| --- | ---: | ---: | ---: | ---: |
| Iterations | 539 | 592 | 325 | 350 |
| Wall time per iteration | 20.59 | 17.57 | 8.72 | 8.64 |
| Kernel launches | 1,340 | 1,339 | 1,185 | 1,185 |
| MoE GEMM (gate-up and down) | 10.88 | 8.04 | 2.01 | 2.00 |
| MoE routing / sort | 0.92 | 0.92 | 0.61 | 0.62 |
| BF16 GEMM, hipBLASLt | 0.73 | 0.71 | 0.78 | 0.77 |
| BF16 GEMM, AITER and Triton | 1.39 | 1.40 | 0.95 | 0.94 |
| Dense block-FP8 GEMM | 0.24 | 0.24 | 0.24 | 0.24 |
| DSA MQA logits | 0.27 | 0.28 | 0.10 | 0.09 |
| Draft stage | 1.42 | 1.41 | 1.09 | 1.08 |

With #57120 both MoE GEMMs run `kernel_moe_gemm` with 16-row blocks at 9-10 requests instead of `kernel_moe_gemm_2lds` with 64-row blocks (43 of 47 launches each); the launch count and every other row are unchanged. At 1 request (6 rows) no row of the table applies.

## Decode — VERIFY batch of 1 request

ms per decode iteration, TP0 trace, graphs-on, 350 iterations, same source, image, AITER, model, and settings as the tables above.

| Component | MI355X kernel | MI355X ms/step | % of step | Launches |
| --- | --- | ---: | ---: | ---: |
| MoE gate-up | AITER CK block-scale FP8 `kernel_moe_gemm` with fused SiLU-and-mul | 1.39 | 16.2% | 47 |
| MoE down | AITER CK block-scale FP8 `kernel_moe_gemm` with routed-weight multiply | 0.62 | 7.2% | 47 |
| MoE routing / sort | `smallm_router_glm_r2_t8_w8`, `_moe_sorting_small_kernel_sorted` | 0.62 | 7.2% | 94 |
| **MoE subtotal** | | **2.62** | **30.6%** | **188** |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.24 | 2.8% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x16x64` 34 launches, `MT16x16x1024` 12, `MT256x16x128` 6, others 14) | 0.77 | 9.0% | 66 |
| BF16 GEMM, AITER | `hgemm_bf16_t16x16x128x6` (34 launches), `hgemm_bf16_t16x32x64x9` (12) | 0.47 | 5.5% | 46 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (62 launches), `_batched_gemm_bf16_kernel` (32) | 0.48 | 5.6% | 94 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.44 | 5.1% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.21 | 2.5% | 51 |
| KDA state/output | `kda_verify_t6_v32_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.25 | 2.9% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.14 | 1.6% | 34 |
| Sparse MLA decode | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.21 | 2.5% | 32 |
| DSA indexer | top-k, MQA logits, k-pool write, KV store, metadata | 0.49 | 5.7% | 59 |
| All-reduce | AITER custom all-reduce `lamportAllReduceWaveSplit` | 0.58 | 6.8% | 106 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.26 | 3.0% | 45 |
| mHC post | `mhc_post_kernel` | 0.19 | 2.2% | 45 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.20 | 2.3% | 45 |
| mHC gram | `mhc_gram::produce`, `mhc_gram::finish` | 0.42 | 4.9% | 90 |
| Other | allgather, RCCL broadcast, elementwise, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, misc | 0.60 | 7.0% | 130 |
| **TOTAL** | | **8.56** | **100.0%** | **1,185** |

Wall time of the iteration is 8.64 ms: 1.08 ms of draft steps, 6.82 ms of VERIFY and 0.41 ms of draft extend.

## EXTEND — 16,384-token prefill chunks, TP4

ms per prefill chunk at batch size 1, TP0 trace, eager (chunks above 2,560 tokens do not replay a graph), same source, image, AITER, model, and settings as the tables above, from a second run of the same command stopped during warm-up, with back-to-back captures of 2 scheduler steps and `record_shapes`. The first column is the mean of 4 chunks captured in the 10 s after warm-up began (15,834 pooled index keys on average, about 63,000 tokens of context). The second is the mean of 11 chunks captured from 20 s to 45 s into AIPerf's cache-pressure warm-up (117,980 pooled index keys on average, about 472,000 tokens of context).

| Component | MI355X kernel | 63K context ms | % of chunk | 472K context ms | % of chunk |
| --- | --- | ---: | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_fwd_split_dim_kernel` | 40.3 | 9.9% | 40.1 | 7.7% |
| DSA top-k | `topk_mode_1::topk_ragged_kpool_kernel` | 6.5 | 1.6% | 31.5 | 6.1% |
| DSA MQA logits | Gluon `_gluon_fp8_mqa_logits_kernel` | 11.3 | 2.8% | 90.9 | 17.5% |
| DSA prep/store + misc | `fast_hadamard_transform_kernel`, `_gather_index_k_scale_prefix_into_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, k-pool assemble and layout kernels | 3.0 | 0.7% | 3.6 | 0.7% |
| **Attention subtotal** | | **61.1** | **15.1%** | **166.0** | **32.0%** |
| MoE gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm` (64-row blocks, pipeline v1) with fused SiLU-and-mul | 54.0 | 13.3% | 53.5 | 10.3% |
| MoE down (gemm2) | SGLang HIP `down_gemm` (31.8 ms) and `down_reduce_s9` (10.0 ms) of #57120 | 41.9 | 10.3% | 41.7 | 8.0% |
| MoE routing / sort | `opus_moe_sorting`, `grouped_topk_kernel`, `_fused_append_shared_experts_kernel` | 4.0 | 1.0% | 4.0 | 0.8% |
| **MoE subtotal** | | **99.9** | **24.6%** | **99.2** | **19.1%** |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT240x256x64` 34 launches, `MT256x256x64` 117, `MT160x128x128` 43, others 50) | 45.2 | 11.1% | 44.6 | 8.6% |
| Dense FP8 GEMM and BF16 cast, Triton | `gemm_kernel_0`, `triton_poi_fused__to_copy_gemm_a16w16_0` | 5.9 | 1.5% | 5.8 | 1.1% |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 3.3 | 0.8% | 3.4 | 0.7% |
| Fused norm + FP8 quant | `_fused_flatten_fp8_group_quant_kernel`, `add_rmsnorm_quant_kernel`, `act_quant_kernel`, layer norm | 3.7 | 0.9% | 3.7 | 0.7% |
| KDA state/output | HIP chunked prefill `kda_intra_kernel` and `kda_recur_*` | 10.8 | 2.7% | 10.7 | 2.1% |
| Causal convolution | `_causal_conv1d_fwd_kernel` | 3.9 | 1.0% | 3.9 | 0.7% |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 1.4 | 0.4% | 1.4 | 0.3% |
| **Dense/KDA subtotal** | | **74.2** | **18.3%** | **73.4** | **14.1%** |
| All-reduce | RCCL `ncclDevKernel_Generic_1` | 120.9 | 29.8% | 120.2 | 23.2% |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 10.3 | 2.5% | 10.3 | 2.0% |
| mHC post | `mhc_post_kernel` | 16.6 | 4.1% | 16.6 | 3.2% |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 14.6 | 3.6% | 14.6 | 2.8% |
| Other | PyTorch elementwise and index kernels, DtoD copies, fills, embedding, misc | 8.1 | 2.0% | 18.5 | 3.6% |
| **Communication/norm subtotal** | | **170.6** | **42.0%** | **180.2** | **34.7%** |
| **TOTAL** | | **405.7** | **100.0%** | **518.7** | **100.0%** |
| Wall time of the chunk | | 408.3 | | 522.0 | |
| Kernel launches | | 2,179 | | 2,447 | |

On the stack without #57120 the same chunks took 67.9 ms and 67.5 ms in gate-up and 57.9 ms and 57.5 ms in down (`kernel_moe_gemm_2lds` for both), at 14,283 and 105,001 pooled index keys.

DSA MQA logits and DSA top-k run 15 launches each per chunk at 63K context and 79 at 472K: the FP32 logits of 16,384 rows are scored in row slices that fit a budget of about 1 GB (`SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04` of free memory), one slice per layer at short context and up to eight at long context. All four TP ranks score the same 16,384 rows; the indexer row split of #52764 covers decode and VERIFY only.

The all-reduce runs 94 launches per chunk through RCCL: a 16,384-token BF16 tensor is 128 MiB, above the AITER custom all-reduce's 64 MiB cutoff.

The hipBLASLt GEMMs of a 16,384-token chunk are the KDA packed input projection `[M, 4096] x [6416, 4096]` (34 launches, 22.7 ms), the KDA output projection `[M, 2048] x [4096, 2048]` (34 launches, 7.0 ms), the MLA and DSA query projections `[M, 1536] x [4096, 1536]` (22 launches, 3.4 ms) and `[M, 4096] x [2048, 4096]` (11 launches, 2.1 ms), the MoE router gate `[M, 4096] x [288, 4096]` (42 launches, 2.4 ms), and KDA and MLA batched GEMMs (4.3 ms). AITER's tuned BF16 table has no row for these shapes at prefill sizes and falls back to torch.

In the 32 chunks of 1,037 to 2,462 tokens captured in the measured-phase run (1,658 tokens and 70.7 ms GPU-busy on average, graph replay), the two MoE GEMM stages take 21.4 ms (30.2%), the AITER custom all-reduce `cross_device_reduce_2stage` 13.2 ms (18.7%), hipBLASLt BF16 GEMMs 6.9 ms (9.8%), sparse MLA 4.5 ms (6.4%) and MQA logits 4.4 ms (6.3%). Chunks below 4,096 tokens keep AITER's down kernel.

Prefill batches logged between the start of the measured phase and the last capture of the measured-phase run (584 TP0 batches, 2,650,726 new tokens, 67,415,296 cached tokens): chunks above 8,192 tokens are 20.2% of batches and 63.5% of new tokens; chunks of 2,561-8,192 tokens are 22.9% of batches and 23.0% of new tokens; chunks up to 2,560 tokens are 56.8% of batches and 13.5% of new tokens and all replay a CUDA graph.

Raw artifacts of the EXTEND table are under `/data2/macui/glm53_fp8_stack/agentx_c16_prefill3` on `smci355-ccs-aus-m12-17` (`torch_profile_prefill`, captures `a1`-`a4` and `b1`-`b10`).
