# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (FP8 stack on the 20261208 image)

ms/decode iteration (draft steps, VERIFY, draft extend) at a VERIFY batch of 9-10 requests, TP0 trace (n_iter=53), graphs-on, AgentX concurrency 16 measured phase, six captures of 40 scheduler steps (`/start_profile`, CPU and GPU activities, `record_shapes`) taken 5 min 03 s to 15 min 01 s into the measured phase, `RM/glm53-flash-fp8-agentx-stack` `0cec857c7e` (upstream main `f0707d2d2e` plus #41615, #48806, #53959, #54755, #55165, #56111) run from `/sgl-workspace/squidward` in `macui-glm53-fp8-agentx` on `smci355-ccs-aus-m12-17`, AITER `09497204a2`, FlyDSL 0.5.0, monokernel not enabled; `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_SIMULATE_ACC_LEN=3.6`. MI355X image `rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208`, model `zai-org/GLM-5.3-Flash` snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e` (block-128 FP8, no `--quantization`), TP4 on GPUs 0-3, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, no HiCache.

The table values are GPU-busy time per iteration. A kernel record runs from dispatch to completion, so a kernel queued behind another is charged only the time after the previous completion; the rows sum to the GPU-busy time. An iteration is one GPU-side `scheduler.run_batch` window. The run returned 745 chat requests with status 200, 0 other, and 0 scheduler exceptions.

## Attention

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.45 | 2.0% | 32 |
| DSA top-k | `topk_mode_1::topk_main_kernel` | 0.44 | 2.0% | 12 |
| DSA MQA logits | Gluon `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` | 0.51 | 2.3% | 13 |
| DSA prep/store + misc | `_kpool_write_tail_and_maybe_compress_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, fused DSA metadata kernels, `_update_kpool_write_plan_kernel` | 0.29 | 1.3% | 34 |
| **Attention subtotal** | | **1.69** | **7.6%** | **91** |

## MoE

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with fused SiLU-and-mul (43 launches), `kernel_moe_gemm` (4) | 7.58 | 33.9% | 47 |
| Down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with routed-weight multiply (43 launches), `kernel_moe_gemm` (4) | 3.89 | 17.4% | 47 |
| Routing / sort | `opus_moe_sorting` (two phases per layer), `grouped_topk_kernel`, `_fused_append_shared_experts_kernel` | 0.84 | 3.7% | 179 |
| **MoE subtotal** | | **12.31** | **55.0%** | **273** |

In VERIFY the two stages together take 22.9 us per launch at 1 request (6 rows), 35.7 us at 2 requests, 44.0 us at 3-4 requests and 129.4 us at 9-10 requests (54-60 rows). Up to 4 requests both stages run `kernel_moe_gemm`; at 9-10 requests both run `kernel_moe_gemm_2lds`.

## Dense GEMM

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.63 | 2.8% | 64 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT16x16x1024` 47 launches, `MT32x32x64` 34, `MT256x64x64` 12, `MT64x64x128` 12, `MT256x16x128` 9, others 19) | 1.38 | 6.2% | 133 |
| BF16 GEMM, AITER | `hgemm_bf16_t64x64x64x5_kst5_w1x4x1` | 0.58 | 2.6% | 34 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` | 0.45 | 2.0% | 50 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.53 | 2.4% | 118 |
| Fused norm + FP8 quant | `add_rmsnorm_quant_kernel`, `_fused_rms_fp8_group_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.28 | 1.3% | 66 |
| KDA state/output | `kda_verify_t6_v64_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.48 | 2.1% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 0.7% | 34 |
| KDA conv window | `_fused_conv_window_scatter_with_mask_kernel` | 0.01 | 0.1% | 2 |
| **Dense/KDA subtotal** | | **4.50** | **20.1%** | **536** |

## Communication and normalization

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| All-reduce | AITER custom all-reduce `lamportAllReduceTwoShotWaveSplit` | 1.27 | 5.7% | 106 |
| All-gather | AITER `allgather_vec` | 0.18 | 0.8% | 6 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.53 | 2.4% | 90 |
| mHC post | `mhc_post_kernel` | 0.42 | 1.9% | 90 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.41 | 1.8% | 90 |
| Other | PyTorch elementwise and index kernels, DtoD copies and fills, metadata copies, embedding, draft top-1, RCCL broadcast | 1.07 | 4.8% | 209 |
| **Communication/norm subtotal** | | **3.88** | **17.3%** | **591** |
| **TOTAL** | | **22.38** | **100.0%** | **1,491** |
| Wall time of the iteration | | 22.47 | | |

The iteration splits into 1.83 ms of draft steps, 19.27 ms of VERIFY and 0.89 ms of draft extend. The GPU is idle for 0.09 ms of it.

## Lever ranking — excluding all-reduce and parity/faster rows

| Rank | Lever | MI355X ms | % of total | Work class |
| ---: | --- | ---: | ---: | --- |
| 1 | MoE gate-up (gemm1) | 7.58 | 33.9% | Kernel work |
| 2 | MoE down (gemm2) | 3.89 | 17.4% | Kernel work |
| 3 | BF16 GEMM, hipBLASLt | 1.38 | 6.2% | Kernel work |
| 4 | MoE routing / sort | 0.84 | 3.7% | Memory / launch work |
| 5 | Dense block-FP8 GEMM | 0.63 | 2.8% | Kernel work |
| 6 | BF16 GEMM, AITER | 0.58 | 2.6% | Kernel work |
| 7 | mHC pre RMSNorm | 0.53 | 2.4% | Kernel work |
| 8 | FP8 activation quant | 0.53 | 2.4% | Memory / launch work |
| 9 | DSA MQA logits | 0.51 | 2.3% | Kernel work |
| 10 | KDA state/output | 0.48 | 2.1% | Kernel work |
| 11 | BF16 GEMM, Triton | 0.45 | 2.0% | Kernel work |
| 12 | Sparse MLA | 0.45 | 2.0% | Kernel work |
| 13 | DSA top-k | 0.44 | 2.0% | Kernel work |
| 14 | mHC post | 0.42 | 1.9% | Kernel work |
| 15 | mHC pre sqrsum | 0.41 | 1.8% | Kernel work |

Iteration time by VERIFY batch: 9.60 ms at 1 request (38 iterations), 11.26 ms at 2 (76), 12.90 ms at 3-4 (8), 16.22 ms at 5-8 (50), 22.47 ms at 9-10 (53). The two MoE GEMM stages take 2.10, 3.22, 4.00, 6.43 and 11.47 ms of it; the rest of the iteration takes 7.41 to 10.91 ms.

Decode batch sizes logged between the start of the measured phase and the last capture (1,400 TP0 decode log lines): 1 request 40.8%, 2 requests 19.4%, 3-4 requests 20.1%, 5-8 requests 13.0%, 9-16 requests 6.7%. Decode is 89.2% of the captured time (3,326 of 3,728 ms) and EXTEND 10.5% (392 ms).

Raw artifacts are under `/data2/macui/glm53_fp8_stack/agentx_c16_profile` on `smci355-ccs-aus-m12-17`: `torch_profile` holds the 24 trace files (six captures, four ranks), `torch_profile_check` the four warm-up traces, `analysis` the per-iteration tables.

## Decode — VERIFY batch of 1 request

ms per decode iteration, TP0 trace, graphs-on, 38 iterations from capture 6, same source, image, AITER, model, and settings as the tables above.

| Component | MI355X kernel | MI355X ms/step | % of step | Launches |
| --- | --- | ---: | ---: | ---: |
| MoE gate-up | AITER CK block-scale FP8 `kernel_moe_gemm` with fused SiLU-and-mul | 1.44 | 15.2% | 47 |
| MoE down | AITER CK block-scale FP8 `kernel_moe_gemm` with routed-weight multiply | 0.66 | 6.9% | 47 |
| MoE routing / sort | `smallm_router_glm_r2_t8_w8`, `_moe_sorting_small_kernel_sorted` | 0.61 | 6.4% | 94 |
| **MoE subtotal** | | **2.71** | **28.5%** | **188** |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.61 | 6.4% | 64 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x16x64` 35 launches, `MT256x16x128` 18, `MT16x16x1024` 12, `MT64x16x128` 12, others 19) | 0.97 | 10.2% | 96 |
| BF16 GEMM, AITER | `hgemm_bf16_t16x16x128x6_ks1_w1x1x1` | 0.40 | 4.2% | 34 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` | 0.26 | 2.7% | 46 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.53 | 5.6% | 118 |
| Fused norm + FP8 quant | `add_rmsnorm_quant_kernel`, `_fused_rms_fp8_group_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.27 | 2.9% | 66 |
| KDA state/output | `kda_verify_t6_v32_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.25 | 2.6% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 1.5% | 34 |
| Sparse MLA decode | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.21 | 2.2% | 32 |
| DSA indexer | top-k, MQA logits, k-pool write, KV store, metadata | 0.43 | 4.5% | 59 |
| All-reduce | AITER custom all-reduce `lamportAllReduceWaveSplit` | 0.90 | 9.5% | 106 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.25 | 2.6% | 45 |
| mHC post | `mhc_post_kernel` | 0.20 | 2.1% | 45 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.21 | 2.2% | 45 |
| mHC gram | `mhc_gram::produce`, `mhc_gram::finish` | 0.42 | 4.4% | 90 |
| Other | allgather, elementwise, DtoD copies and fills, metadata copies, embedding, draft top-1, misc | 0.76 | 8.0% | 158 |
| **TOTAL** | | **9.51** | **100.0%** | **1,261** |

Wall time of the iteration is 9.60 ms: 1.42 ms of draft steps, 7.36 ms of VERIFY and 0.50 ms of draft extend.

## EXTEND — AgentX prefill chunks, TP4

ms per prefill chunk at batch size 1, TP0 trace, eager (chunks above 2,560 tokens do not replay a graph), same source, image, AITER, model, and settings as the tables above. The 5,246-token chunk is from capture 2 with a cached prefix. The 16,384-token column is the mean of two chunks from a 3-step capture taken during warm-up with an empty prefix cache.

| Component | MI355X kernel | 5,246 tokens ms | % of chunk | 16,384 tokens ms | % of chunk |
| --- | --- | ---: | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_fwd_split_dim_kernel` | 13.6 | 7.9% | 39.8 | 6.8% |
| DSA top-k | `topk_mode_1::topk_ragged_kpool_kernel` | 4.2 | 2.4% | 41.7 | 7.1% |
| DSA MQA logits | Gluon `_gluon_fp8_mqa_logits_kernel` | 10.9 | 6.4% | 118.6 | 20.2% |
| DSA prep/store + misc | `fast_hadamard_transform_kernel`, `_gather_index_k_scale_prefix_into_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, k-pool assemble and layout kernels | 1.3 | 0.7% | 3.8 | 0.6% |
| **Attention subtotal** | | **29.9** | **17.5%** | **203.9** | **34.7%** |
| MoE gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with fused SiLU-and-mul | 25.8 | 15.0% | 67.3 | 11.4% |
| MoE down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with routed-weight multiply | 20.2 | 11.8% | 57.7 | 9.8% |
| MoE routing / sort | `opus_moe_sorting`, `grouped_topk_kernel`, `_fused_append_shared_experts_kernel` | 2.1 | 1.2% | 4.0 | 0.7% |
| **MoE subtotal** | | **48.0** | **28.0%** | **129.0** | **21.9%** |
| BF16 GEMM, hipBLASLt | `Cijk_*` (largest: `MT192x240x64` and `MT240x256x64`, 34 launches) | 16.5 | 9.6% | 40.2 | 6.8% |
| BF16 GEMM, Triton | `gemm_kernel_0`, `triton_poi_fused__to_copy_gemm_a16w16_0` | 2.9 | 1.7% | 7.3 | 1.2% |
| BF16 GEMM, AITER | `hgemm_bf16_t256x256x64x2_ks1_w2x4x1` | 0.8 | 0.5% | 0.0 | 0.0% |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.8 | 0.5% | 2.4 | 0.4% |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 1.4 | 0.8% | 4.0 | 0.7% |
| Fused norm + FP8 quant | `_fused_flatten_fp8_group_quant_kernel`, `act_quant_kernel`, `_fused_rms_fp8_group_quant_kernel`, `add_rmsnorm_quant_kernel`, layer norm | 1.3 | 0.7% | 3.8 | 0.6% |
| KDA state/output | HIP chunked prefill `kda_intra_kernel` and `kda_recur_*` | 4.4 | 2.6% | 11.0 | 1.9% |
| Causal convolution | `_causal_conv1d_fwd_kernel` | 1.4 | 0.8% | 3.9 | 0.7% |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.5 | 0.3% | 1.4 | 0.2% |
| **Dense/KDA subtotal** | | **30.2** | **17.6%** | **74.0** | **12.6%** |
| All-reduce | AITER `cross_device_reduce_2stage` at 5,246 tokens; RCCL `ncclDevKernel_Generic_1` at 16,384 tokens | 41.7 | 24.4% | 116.8 | 19.8% |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 3.6 | 2.1% | 10.6 | 1.8% |
| mHC post | `mhc_post_kernel` | 5.6 | 3.2% | 16.9 | 2.9% |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 5.6 | 3.2% | 14.5 | 2.5% |
| Other | PyTorch elementwise and index kernels, DtoD copies, fills, embedding, misc | 6.8 | 4.0% | 22.6 | 3.8% |
| **Communication/norm subtotal** | | **63.3** | **36.9%** | **181.4** | **30.8%** |
| **TOTAL** | | **171.4** | **100.0%** | **588.4** | **100.0%** |
| Wall time of the chunk | | 173.2 | | 592.8 | |

DSA MQA logits and DSA top-k run 12 launches each in the 5,246-token chunk and 96 launches each in a 16,384-token chunk. The all-reduce runs 94 launches in both.

Prefill batches logged between the start of the measured phase and the last capture (584 TP0 batches, 2,590,016 new tokens, 67,760,896 cached tokens): chunks above 8,192 tokens are 19.2% of batches and 61.3% of new tokens; chunks of 2,561-8,192 tokens are 24.5% of batches and 25.1% of new tokens; chunks up to 2,560 tokens are 56.3% of batches and 13.6% of new tokens and all replay a CUDA graph.
