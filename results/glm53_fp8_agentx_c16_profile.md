# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (FP8 stack on the 20261208 image)

ms/decode iteration (draft steps, VERIFY, draft extend) at a VERIFY batch of 9-10 requests, TP0 trace (n_iter=21), graphs-on, AgentX concurrency 16 measured phase, six captures of 40 scheduler steps (`/start_profile`, CPU and GPU activities, `record_shapes`) taken 5 min 04 s to 15 min 02 s into the measured phase, `RM/glm53-flash-fp8-agentx-stack` `efffab9e41` (upstream main `f0707d2d2e` plus #41615, #48806, #53959, #54755, #55165, #56111, #51128, #52764, #52765, with the draft `lm_head` kept in BF16) run from `/sgl-workspace/squidward` in `macui-glm53-fp8-agentx` on `smci355-ccs-aus-m12-17`, AITER `09497204a2`, FlyDSL 0.5.0, monokernel not enabled; `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_SIMULATE_ACC_LEN=3.6`, `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04`. MI355X image `rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208`, model `zai-org/GLM-5.3-Flash` snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e` (block-128 FP8, no `--quantization`), TP4 on GPUs 0-3, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, no HiCache.

The table values are GPU-busy time per iteration. A kernel record runs from dispatch to completion, so a kernel queued behind another is charged only the time after the previous completion; the rows sum to the GPU-busy time. An iteration is one GPU-side `scheduler.run_batch` window. The run returned 781 chat requests with status 200, 0 other, and 0 scheduler exceptions.

## Attention

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.45 | 2.1% | 32 |
| DSA top-k | `topk_mode_1::topk_main_kernel` | 0.41 | 2.0% | 12 |
| DSA MQA logits | Gluon `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`, this rank's requests only | 0.29 | 1.4% | 13 |
| DSA prep/store + misc | `_kpool_write_tail_and_maybe_compress_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, fused DSA metadata kernels, `_update_kpool_write_plan_kernel` | 0.24 | 1.2% | 34 |
| **Attention subtotal** | | **1.39** | **6.7%** | **91** |

## MoE

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with fused SiLU-and-mul (43 launches), `kernel_moe_gemm` (4) | 7.25 | 35.0% | 47 |
| Down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with routed-weight multiply (43 launches), `kernel_moe_gemm` (4) | 3.60 | 17.4% | 47 |
| Routing / sort | `opus_moe_sorting` (two phases per layer), `_router_gemv_split_k_kernel`, `_router_triton_kernel` | 0.93 | 4.5% | 180 |
| **MoE subtotal** | | **11.78** | **56.9%** | **274** |

In VERIFY the two stages together take 22.6 us per launch at 1 request (6 rows), 30.4 us at 2 requests, 52.7 us at 4 requests and 130.2 us at 9-11 requests (54-66 rows). Up to 2 requests both stages run `kernel_moe_gemm`; at 9-11 requests both run `kernel_moe_gemm_2lds`.

## Dense GEMM

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.24 | 1.2% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x32x64` 34 launches, `MT16x16x1024` 16, `MT256x16x128` 5, others 3) | 0.72 | 3.5% | 58 |
| BF16 GEMM, AITER | `hgemm_bf16_t64x64x64x5` (34 launches), `hgemm_bf16_t32x32x128x5` (12), `hgemm_bf16_t16x32x128x6` (4) | 0.72 | 3.5% | 50 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (62 launches), `_batched_gemm_bf16_kernel` (32) | 0.69 | 3.3% | 94 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.45 | 2.2% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.22 | 1.1% | 51 |
| KDA state/output | `kda_verify_t6_v64_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.48 | 2.3% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 0.7% | 34 |
| KDA conv window | `_fused_conv_window_scatter_with_mask_kernel` | 0.01 | 0.1% | 2 |
| **Dense/KDA subtotal** | | **3.68** | **17.8%** | **443** |

## Communication and normalization

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| All-reduce | AITER custom all-reduce `lamportAllReduceTwoShotWaveSplit` | 1.34 | 6.5% | 106 |
| RCCL collectives | `ncclDevKernel_Generic_1` (3 launches at 1-2 requests, 14 once the indexer row split is active) | 0.31 | 1.5% | 14 |
| All-gather | AITER `allgather_vec` | 0.18 | 0.9% | 6 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.52 | 2.5% | 90 |
| mHC post | `mhc_post_kernel` | 0.41 | 2.0% | 90 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.42 | 2.0% | 90 |
| Other | PyTorch elementwise and index kernels, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, fused draft input norm | 0.67 | 3.2% | 136 |
| **Communication/norm subtotal** | | **3.86** | **18.6%** | **532** |
| **TOTAL** | | **20.70** | **100.0%** | **1,340** |
| Wall time of the iteration | | 20.93 | | |

The iteration splits into 1.53 ms of draft steps, 18.08 ms of VERIFY and 0.84 ms of draft extend.

## Lever ranking — excluding all-reduce and parity/faster rows

| Rank | Lever | MI355X ms | % of total | Work class |
| ---: | --- | ---: | ---: | --- |
| 1 | MoE gate-up (gemm1) | 7.25 | 35.0% | Kernel work |
| 2 | MoE down (gemm2) | 3.60 | 17.4% | Kernel work |
| 3 | MoE routing / sort | 0.93 | 4.5% | Memory / launch work |
| 4 | BF16 GEMM, hipBLASLt | 0.72 | 3.5% | Kernel work |
| 5 | BF16 GEMM, AITER | 0.72 | 3.5% | Kernel work |
| 6 | BF16 GEMM, Triton | 0.69 | 3.3% | Kernel work |
| 7 | mHC pre RMSNorm | 0.52 | 2.5% | Kernel work |
| 8 | KDA state/output | 0.48 | 2.3% | Kernel work |
| 9 | FP8 activation quant | 0.45 | 2.2% | Memory / launch work |
| 10 | Sparse MLA | 0.45 | 2.1% | Kernel work |
| 11 | mHC pre sqrsum | 0.42 | 2.0% | Kernel work |
| 12 | mHC post | 0.41 | 2.0% | Kernel work |
| 13 | DSA top-k | 0.41 | 2.0% | Kernel work |
| 14 | DSA MQA logits | 0.29 | 1.4% | Kernel work |
| 15 | Dense block-FP8 GEMM | 0.24 | 1.2% | Kernel work |

Iteration time by VERIFY batch: 9.04 ms at 1 request (68 iterations), 10.37 ms at 2 (45), 12.45 ms at 4 (38), 20.93 ms at 9-10 (21), 22.05 ms at 11 (50). The two MoE GEMM stages take 2.07, 2.78, 4.72, 10.85 and 11.89 ms of it; the rest of the iteration takes 6.80 to 10.06 ms.

Decode batch sizes logged between the start of the measured phase and the last capture (1,445 TP0 decode log lines): 1 request 41.7%, 2 requests 19.5%, 3-4 requests 21.5%, 5-8 requests 11.6%, 9-16 requests 5.7%. Decode is 86.4% of the captured time (3,135 of 3,627 ms) and EXTEND 8.9% (322 ms).

Raw artifacts are under `/data2/macui/glm53_fp8_stack/agentx_c16_profile2` on `smci355-ccs-aus-m12-17`: `torch_profile` holds the 24 trace files (six captures, four ranks), `analysis` the per-iteration tables.

### Decode iteration with and without #51128, #52764 and #52765

Two separate AgentX runs with the same command, not an interleaved A/B: `0cec857c7e` is the stack without the three PRs (profiled 18:37-18:48 UTC), `efffab9e41` the stack above. Values are ms per decode iteration at the same VERIFY batch.

| Component | 9-10 requests, `0cec857c7e` | 9-10 requests, `efffab9e41` | 1 request, `0cec857c7e` | 1 request, `efffab9e41` |
| --- | ---: | ---: | ---: | ---: |
| Iterations | 53 | 21 | 38 | 68 |
| Wall time per iteration | 22.47 | 20.93 | 9.60 | 9.04 |
| Kernel launches | 1,491 | 1,340 | 1,261 | 1,185 |
| MoE GEMM (gate-up and down) | 11.47 | 10.85 | 2.10 | 2.07 |
| MoE routing / sort | 0.84 | 0.93 | 0.61 | 0.62 |
| BF16 GEMM, hipBLASLt | 1.38 | 0.72 | 0.97 | 0.76 |
| BF16 GEMM, AITER and Triton | 1.03 | 1.41 | 0.66 | 0.96 |
| Dense block-FP8 GEMM | 0.63 | 0.24 | 0.61 | 0.24 |
| DSA MQA logits | 0.51 | 0.29 | 0.06 | 0.13 |
| Draft stage | 1.83 | 1.53 | 1.42 | 1.14 |

With the three PRs the MoE router gate leaves hipBLASLt from 3 requests up (47 `MT16x16x1024` launches become `_router_gemv_split_k_kernel` and `_router_triton_kernel`), the DSA `q_a`/`q_b` projections run in BF16 on AITER and Triton kernels (42 fewer block-FP8 launches), the MLA absorb BMMs run on `_batched_gemm_bf16_kernel`, and from 4 requests each rank scores a quarter of the requests in the indexer.

## Decode — VERIFY batch of 1 request

ms per decode iteration, TP0 trace, graphs-on, 68 iterations from captures 5 and 6, same source, image, AITER, model, and settings as the tables above.

| Component | MI355X kernel | MI355X ms/step | % of step | Launches |
| --- | --- | ---: | ---: | ---: |
| MoE gate-up | AITER CK block-scale FP8 `kernel_moe_gemm` with fused SiLU-and-mul | 1.42 | 16.0% | 47 |
| MoE down | AITER CK block-scale FP8 `kernel_moe_gemm` with routed-weight multiply | 0.66 | 7.4% | 47 |
| MoE routing / sort | `smallm_router_glm_r2_t8_w8`, `_moe_sorting_small_kernel_sorted` | 0.62 | 6.9% | 94 |
| **MoE subtotal** | | **2.69** | **30.3%** | **188** |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.24 | 2.7% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x16x64` 34 launches, `MT16x16x1024` 12, `MT256x16x128` 6, others 14) | 0.76 | 8.6% | 66 |
| BF16 GEMM, AITER | `hgemm_bf16_t16x16x128x6` (34 launches), `hgemm_bf16_t16x32x64x9` (12) | 0.47 | 5.3% | 46 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (62 launches), `_batched_gemm_bf16_kernel` (32) | 0.48 | 5.4% | 94 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.44 | 4.9% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.22 | 2.5% | 51 |
| KDA state/output | `kda_verify_t6_v32_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.26 | 2.9% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 1.6% | 34 |
| Sparse MLA decode | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.21 | 2.4% | 32 |
| DSA indexer | top-k, MQA logits, k-pool write, KV store, metadata | 0.60 | 6.8% | 59 |
| All-reduce | AITER custom all-reduce `lamportAllReduceWaveSplit` | 0.68 | 7.6% | 106 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.24 | 2.7% | 45 |
| mHC post | `mhc_post_kernel` | 0.20 | 2.2% | 45 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.20 | 2.3% | 45 |
| mHC gram | `mhc_gram::produce`, `mhc_gram::finish` | 0.42 | 4.8% | 90 |
| Other | allgather, RCCL broadcast, elementwise, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, misc | 0.61 | 6.9% | 130 |
| **TOTAL** | | **8.87** | **100.0%** | **1,185** |

Wall time of the iteration is 9.04 ms: 1.14 ms of draft steps, 7.11 ms of VERIFY and 0.43 ms of draft extend.

## EXTEND — 16,384-token prefill chunks, TP4

ms per prefill chunk at batch size 1, TP0 trace, eager (chunks above 2,560 tokens do not replay a graph), same source, image, AITER, model, and settings as the tables above, from a second run of the same command stopped after two captures during warm-up. The first column is the mean of 5 chunks from a 12-step capture taken as warm-up began (14,283 pooled index keys on average, about 57,000 tokens of context). The second is the mean of 26 chunks from a 40-step capture taken 20 s into AIPerf's cache-pressure warm-up (105,001 pooled index keys on average, about 420,000 tokens of context).

| Component | MI355X kernel | 57K context ms | % of chunk | 420K context ms | % of chunk |
| --- | --- | ---: | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_fwd_split_dim_kernel` | 40.2 | 9.3% | 39.8 | 7.2% |
| DSA top-k | `topk_mode_1::topk_ragged_kpool_kernel` | 6.2 | 1.4% | 33.4 | 6.0% |
| DSA MQA logits | Gluon `_gluon_fp8_mqa_logits_kernel` | 10.4 | 2.4% | 96.7 | 17.4% |
| DSA prep/store + misc | `fast_hadamard_transform_kernel`, `_gather_index_k_scale_prefix_into_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, k-pool assemble and layout kernels | 2.9 | 0.7% | 3.6 | 0.7% |
| **Attention subtotal** | | **59.7** | **13.8%** | **173.5** | **31.2%** |
| MoE gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with fused SiLU-and-mul | 67.9 | 15.7% | 67.5 | 12.1% |
| MoE down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm_2lds` with routed-weight multiply | 57.9 | 13.4% | 57.5 | 10.3% |
| MoE routing / sort | `opus_moe_sorting`, `grouped_topk_kernel`, `_fused_append_shared_experts_kernel` | 4.0 | 0.9% | 4.0 | 0.7% |
| **MoE subtotal** | | **129.7** | **30.1%** | **128.9** | **23.2%** |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT240x256x64` 34 launches, `MT256x256x64` 117, `MT160x128x128` 43, others 50) | 45.3 | 10.5% | 44.7 | 8.0% |
| Dense FP8 GEMM and BF16 cast, Triton | `gemm_kernel_0`, `triton_poi_fused__to_copy_gemm_a16w16_0` | 5.7 | 1.3% | 5.5 | 1.0% |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 3.3 | 0.8% | 3.3 | 0.6% |
| Fused norm + FP8 quant | `_fused_flatten_fp8_group_quant_kernel`, `add_rmsnorm_quant_kernel`, `act_quant_kernel`, layer norm | 3.7 | 0.9% | 3.7 | 0.7% |
| KDA state/output | HIP chunked prefill `kda_intra_kernel` and `kda_recur_*` | 11.0 | 2.5% | 10.9 | 2.0% |
| Causal convolution | `_causal_conv1d_fwd_kernel` | 3.9 | 0.9% | 3.9 | 0.7% |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 1.4 | 0.3% | 1.4 | 0.3% |
| **Dense/KDA subtotal** | | **74.3** | **17.2%** | **73.4** | **13.2%** |
| All-reduce | RCCL `ncclDevKernel_Generic_1` | 118.6 | 27.5% | 118.7 | 21.4% |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 10.2 | 2.4% | 10.2 | 1.8% |
| mHC post | `mhc_post_kernel` | 16.8 | 3.9% | 16.7 | 3.0% |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 14.5 | 3.4% | 14.5 | 2.6% |
| Other | PyTorch elementwise and index kernels, DtoD copies, fills, embedding, misc | 8.0 | 1.9% | 19.6 | 3.5% |
| **Communication/norm subtotal** | | **168.0** | **38.9%** | **179.7** | **32.3%** |
| **TOTAL** | | **431.7** | **100.0%** | **555.5** | **100.0%** |
| Wall time of the chunk | | 435.4 | | 559.4 | |
| Kernel launches | | 2,132 | | 2,415 | |

DSA MQA logits and DSA top-k run 14 launches each per chunk at 57K context and 81 at 420K: the FP32 logits of 16,384 rows are scored in row slices that fit a budget of about 1.1 GB (`SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04` of free memory), one slice per layer at short context and up to eight at long context. The kernel scores 200-217 billion row-key pairs per second at either context. All four TP ranks score the same 16,384 rows; the indexer row split of #52764 covers decode and VERIFY only.

The all-reduce runs 94 launches per chunk through RCCL: a 16,384-token BF16 tensor is 128 MiB, above the AITER custom all-reduce's 64 MiB cutoff.

The hipBLASLt GEMMs of a 16,384-token chunk are the KDA packed input projection `[M, 4096] x [6416, 4096]` (34 launches, 23.1 ms), the KDA output projection `[M, 2048] x [4096, 2048]` (34 launches, 7.0 ms), the MLA and DSA query projections `[M, 1536] x [4096, 1536]` (22 launches, 3.5 ms) and `[M, 4096] x [2048, 4096]` (11 launches, 2.2 ms), the MoE router gate `[M, 4096] x [288, 4096]` (42 launches, 2.5 ms), and KDA and MLA batched GEMMs (4.3 ms). AITER's tuned BF16 table has no row for these shapes at prefill sizes and falls back to torch.

In the 1,980-token chunk of the measured-phase run (78.0 ms GPU-busy, graph replay), the two MoE GEMM stages take 26.8 ms (34.3%), the AITER custom all-reduce `cross_device_reduce_2stage` 14.7 ms (18.8%), hipBLASLt BF16 GEMMs 7.4 ms (9.5%), sparse MLA 4.5 ms (5.7%) and MQA logits 3.7 ms (4.7%).

Prefill batches logged between the start of the measured phase and the last capture of the measured-phase run (600 TP0 batches, 2,688,833 new tokens, 67,863,296 cached tokens): chunks above 8,192 tokens are 19.7% of batches and 62.7% of new tokens; chunks of 2,561-8,192 tokens are 23.5% of batches and 23.8% of new tokens; chunks up to 2,560 tokens are 56.8% of batches and 13.5% of new tokens and all replay a CUDA graph.

Raw artifacts of the EXTEND table are under `/data2/macui/glm53_fp8_stack/agentx_c16_prefill` on `smci355-ccs-aus-m12-17` (`torch_profile`, captures `p1` and `p2`).
