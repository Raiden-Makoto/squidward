# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (FP8 stack with the monokernel wide launch, 20261208 image)

ms/decode iteration (draft steps, VERIFY, draft extend) at a VERIFY batch of 9-10 requests, TP0 trace (n_iter=492), graphs-on, AgentX concurrency 16 measured phase, 1,370 back-to-back captures of 3 scheduler steps (`/start_profile`, CPU and GPU activities) taken 5 min to 15 min into the measured phase, `RM/glm53-flash-fp8-agentx-stack` `173ef35828` (upstream main `f0707d2d2e` plus #41615, #48806, #53959, #54755, #55165, #56111, #51128, #52764, #52765, #57120, with the draft `lm_head` kept in BF16) run from `/sgl-workspace/squidward` in `macui-glm53-fp8-agentx` on `smci355-ccs-aus-m12-17`, AITER `09497204a2`, FlyDSL 0.5.0, with `--enable-amd-monokernel` and the monokernel of sgl-amd-mono#329 (`3716c4919c`: sgl-amd-mono main `f7dbb64e7a` plus sgl-amd-mono #186 and #268) from `/sgl-workspace/sgl-amd-mono-fp8-wide`; `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_SIMULATE_ACC_LEN=3.6`, `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04`. MI355X image `rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208`, model `zai-org/GLM-5.3-Flash` snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e` (block-128 FP8, no `--quantization`), TP4 on GPUs 0-3, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, no HiCache.

The table values are GPU-busy time per iteration. A kernel record runs from dispatch to completion, so a kernel queued behind another is charged only the time after the previous completion; the rows sum to the GPU-busy time. An iteration is one GPU-side `scheduler.run_batch` window. The run returned 739 chat requests with status 200, 0 other, and 0 scheduler exceptions. All four ranks logged the monokernel on target verify.

## Lever ranking — excluding all-reduce and parity/faster rows

| Rank | Lever | MI355X ms | % of total | Work class |
| ---: | --- | ---: | ---: | --- |
| 1 | MoE gate-up (gemm1) | 5.27 | 32.0% | Kernel work |
| 2 | Monokernel wide layer launch | 3.38 | 20.5% | Kernel work |
| 3 | MoE down (gemm2) | 2.45 | 14.9% | Kernel work |
| 4 | BF16 GEMM, hipBLASLt | 0.56 | 3.4% | Kernel work |
| 5 | Sparse MLA | 0.44 | 2.7% | Kernel work |
| 6 | MoE routing / sort | 0.44 | 2.7% | Memory / launch work |
| 7 | FP8 activation quant | 0.44 | 2.6% | Memory / launch work |
| 8 | DSA top-k | 0.36 | 2.2% | Kernel work |
| 9 | BF16 GEMM, Triton | 0.31 | 1.9% | Kernel work |
| 10 | DSA MQA logits | 0.28 | 1.7% | Kernel work |
| 11 | Dense block-FP8 GEMM | 0.24 | 1.5% | Kernel work |
| 12 | BF16 GEMM, AITER | 0.18 | 1.1% | Kernel work |
| 13 | KDA state/output | 0.13 | 0.8% | Kernel work |

## Attention

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.44 | 2.7% | 32 |
| DSA top-k | `topk_mode_1::topk_main_kernel` | 0.36 | 2.2% | 12 |
| DSA MQA logits | Gluon `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`, this rank's requests only | 0.28 | 1.7% | 13 |
| DSA prep/store + misc | `_kpool_write_tail_and_maybe_compress_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, fused DSA metadata kernels, `_update_kpool_write_plan_kernel` | 0.24 | 1.4% | 34 |
| **Attention subtotal** | | **1.31** | **7.9%** | **91** |

## MoE

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm` (16-row blocks) with fused SiLU-and-mul | 5.27 | 32.0% | 47 |
| Down (gemm2) | AITER CK block-scale FP8 `kernel_moe_gemm` (16-row blocks) with routed-weight multiply | 2.45 | 14.9% | 47 |
| Routing / sort | `opus_moe_sorting` (86 launches, two phases per layer); routers and small sort of the layers outside the wide launch (10) | 0.44 | 2.7% | 96 |
| **MoE subtotal** | | **8.16** | **49.5%** | **190** |

Both stages run `kernel_moe_gemm` at every batch size; from 33 rows the block size comes from the row table of #57120. The routed experts stay on SGLang's AITER path under the wide launch; the router of the covered layers runs inside the launch.

## Monokernel

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Wide layer launch, layer body | FlyDSL `g53w_layer_r72_t6_tp4_s1_iw1_route_t11_b1` | 2.79 | 16.9% | 31 |
| Wide layer launch, seams of the DSA layers | `g53w_layer_r72_t6_tp4_s1_iw1_route_t11_b0` (11 launches), `g53w_layer_r72_t6_tp4_s1_iw1_agate_*_b0` (11) | 0.59 | 3.6% | 22 |
| **Monokernel subtotal** | | **3.38** | **20.5%** | **53** |

9-10 requests (54-60 rows) run the 72-row build; the builds are 18, 24, 36, 48, 72, 96, 144 and 192 rows. Against the same stack without the monokernel (table below), the launch takes the place of the KDA kernels (35 launches down to 4), the mHC kernels (270 down to 19), the custom all-reduce (106 down to 23), the per-layer routers (86 down to 2) and BF16 GEMMs (202 down to 109).

## Dense GEMM

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.24 | 1.5% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT16x16x1024` 16 launches, `MT256x16x128` 5, `MT32x32x64` 3, others 3) | 0.56 | 3.4% | 27 |
| BF16 GEMM, AITER | `hgemm_bf16_t32x32x128x5` (12 launches), `hgemm_bf16_t16x32x128x6` (4), `hgemm_bf16_t64x64x64x5` (3) | 0.18 | 1.1% | 19 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (31 launches), `_batched_gemm_bf16_kernel` (16) | 0.31 | 1.9% | 47 |
| MLA v absorb | Triton `_v_absorb_kernel`, selected by SGLang when the monokernel is enabled | 0.07 | 0.4% | 16 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.44 | 2.6% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.22 | 1.3% | 51 |
| KDA state/output | `kda_replayssm_exact_fold_kernel`, `kda_verify_t6_v64_h16_hv16_iw1_sbf16` | 0.13 | 0.8% | 4 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.01 | 0.1% | 3 |
| KDA conv window | `_fused_conv_window_scatter_with_mask_kernel` | 0.01 | 0.1% | 2 |
| **Dense/KDA subtotal** | | **2.17** | **13.2%** | **288** |

## Communication and normalization

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| All-reduce | AITER custom all-reduce `lamportAllReduceTwoShotWaveSplit` | 0.19 | 1.2% | 23 |
| RCCL collectives | `ncclDevKernel_Generic_1` (3 launches at 1-2 requests, 14 once the indexer row split is active) | 0.36 | 2.2% | 14 |
| All-gather | AITER `allgather_vec` | 0.19 | 1.1% | 6 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.04 | 0.2% | 6 |
| mHC post | `mhc_post_kernel` | 0.03 | 0.2% | 7 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.03 | 0.2% | 6 |
| Other | PyTorch elementwise and index kernels, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, fused draft input norm | 0.63 | 3.8% | 129 |
| **Communication/norm subtotal** | | **1.46** | **8.9%** | **191** |
| **TOTAL** | | **16.49** | **100.0%** | **813** |
| Wall time of the iteration | | 16.59 | | |

The iteration splits into 1.37 ms of draft steps, 14.05 ms of VERIFY and 0.72 ms of draft extend.

Iteration time by VERIFY batch: 8.69 ms at 1 request (610 iterations), 10.20 ms at 2 (532), 10.67 ms at 3 (577), 11.51 ms at 4 (417), 13.94 ms at 5-8 (1,120), 16.59 ms at 9-10 (492), 17.33 ms at 11 (165), 17.85 ms at 12-13 (90). The two MoE GEMM stages take 2.01, 3.12, 3.93, 4.48, 6.08, 7.72, 8.31 and 8.72 ms of it. The wide launch takes 2.49 ms at 3 requests, 2.55 at 4, 2.93 at 5-8, 3.38 at 9-10, 3.43 at 11 and 3.51 at 12-13; steps of 1 and 2 requests run SGLang's path.

Decode batch sizes logged between the start of the measured phase and the last capture (1,208 TP0 decode log lines): 1 request 31.4%, 2 requests 18.0%, 3-4 requests 26.0%, 5-8 requests 16.4%, 9-16 requests 8.3%. 50.7% of the lines are at 3 or more requests.

Raw artifacts are under `/data2/macui/glm53_fp8_stack/agentx_c16_profile_mono` on `smci355-ccs-aus-m12-17`: `torch_profile` holds the 5,480 trace files (1,370 captures, four ranks), `analysis` the per-iteration tables.

## Decode iteration with and without the monokernel

Two separate AgentX runs with the same command, not an interleaved A/B: the first column of each pair is the stack at `b50f9511f8` without `--enable-amd-monokernel` (profiled December 11, 00:07-00:30 UTC, with the same capture procedure, 1,376 captures), the second the run above. Values are ms per decode iteration at the same VERIFY batch.

| Component | 9-10 requests, without | 9-10 requests, with | 4 requests, without | 4 requests, with |
| --- | ---: | ---: | ---: | ---: |
| Iterations | 592 | 492 | 448 | 417 |
| Wall time per iteration | 17.57 | 16.59 | 12.61 | 11.51 |
| Kernel launches | 1,339 | 813 | 1,289 | 775 |
| Monokernel wide layer launch | - | 3.38 | - | 2.55 |
| KDA state/output and gated RMSNorm | 0.63 | 0.15 | 0.44 | 0.08 |
| mHC pre RMSNorm, pre sqrsum and post | 1.32 | 0.09 | 1.29 | 0.09 |
| All-reduce, AITER custom | 1.03 | 0.19 | 0.76 | 0.16 |
| MoE routing / sort | 0.92 | 0.44 | 0.73 | 0.29 |
| BF16 GEMM, hipBLASLt | 0.71 | 0.56 | 0.76 | 0.61 |
| BF16 GEMM, AITER and Triton, and MLA v absorb | 1.40 | 0.56 | 1.10 | 0.46 |
| MoE GEMM (gate-up and down) | 8.04 | 7.72 | 4.79 | 4.48 |
| Dense block-FP8 GEMM | 0.24 | 0.24 | 0.20 | 0.20 |
| DSA MQA logits | 0.28 | 0.28 | 0.13 | 0.13 |
| Draft stage | 1.41 | 1.37 | 1.15 | 1.17 |

With the monokernel the iteration is 5.6% shorter at 9-10 requests and 8.7% shorter at 4 requests. Across batch sizes it goes from 11.59 to 10.67 ms at 3 requests, 14.86 to 13.94 ms at 5-8 and 18.87 to 17.33 ms at 11. At 1 and 2 requests the wide launch does not run and the iteration is 8.64 and 10.11 ms without, 8.69 and 10.20 ms with.

## Decode — VERIFY batch of 1 request

ms per decode iteration, TP0 trace, graphs-on, 610 iterations, same source, image, AITER, model, and settings as the tables above. The wide launch does not run at 1 request.

| Component | MI355X kernel | MI355X ms/step | % of step | Launches |
| --- | --- | ---: | ---: | ---: |
| MoE gate-up | AITER CK block-scale FP8 `kernel_moe_gemm` with fused SiLU-and-mul | 1.39 | 16.1% | 47 |
| MoE down | AITER CK block-scale FP8 `kernel_moe_gemm` with routed-weight multiply | 0.62 | 7.2% | 47 |
| MoE routing / sort | `smallm_router_glm_r2_t8_w8`, `_moe_sorting_small_kernel_sorted` | 0.62 | 7.1% | 94 |
| **MoE subtotal** | | **2.63** | **30.5%** | **188** |
| Dense block-FP8 GEMM | AITER CK `kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle` | 0.25 | 2.9% | 22 |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT32x16x64` 34 launches, `MT16x16x1024` 12, `MT256x16x128` 6, others 14) | 0.78 | 9.0% | 66 |
| BF16 GEMM, AITER | `hgemm_bf16_t16x16x128x6` (34 launches), `hgemm_bf16_t16x32x64x9` (12) | 0.47 | 5.5% | 46 |
| BF16 GEMM, Triton | `_gemm_a16_w16_kernel` (62 launches), `_batched_gemm_bf16_kernel` (16), `_v_absorb_kernel` (16) | 0.47 | 5.5% | 94 |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 0.44 | 5.1% | 97 |
| Fused norm + FP8 quant | `fused_qk_rmsnorm_kernel`, `add_rmsnorm_quant_kernel`, `_fused_flatten_fp8_group_quant_kernel`, `_fused_clamp_silu_mul_kernel` | 0.22 | 2.5% | 51 |
| KDA state/output | `kda_verify_t6_v32_h16_hv16_iw1_sbf16`, `kda_replayssm_exact_fold_kernel` | 0.26 | 3.0% | 35 |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 0.15 | 1.7% | 34 |
| Sparse MLA decode | Triton `_sparse_mla_split_k_kernel` and `_sparse_mla_reduce_kernel` | 0.21 | 2.5% | 32 |
| DSA indexer | top-k, MQA logits, k-pool write, KV store, metadata | 0.48 | 5.6% | 59 |
| All-reduce | AITER custom all-reduce `lamportAllReduceWaveSplit` | 0.60 | 7.0% | 106 |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 0.25 | 3.0% | 45 |
| mHC post | `mhc_post_kernel` | 0.19 | 2.2% | 45 |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 0.20 | 2.3% | 45 |
| mHC gram | `mhc_gram::produce`, `mhc_gram::finish` | 0.42 | 4.9% | 90 |
| Other | allgather, RCCL broadcast, elementwise, DtoD copies and fills, metadata copies, embedding, draft top-1 and softcap, misc | 0.61 | 7.0% | 130 |
| **TOTAL** | | **8.61** | **100.0%** | **1,185** |

Wall time of the iteration is 8.69 ms: 1.10 ms of draft steps, 6.86 ms of VERIFY and 0.41 ms of draft extend.

## EXTEND — 16,384-token prefill chunks, TP4

ms per prefill chunk at batch size 1, TP0 trace, eager (chunks above 2,560 tokens do not replay a graph), same source, image, AITER, model, monokernel and settings as the tables above, from a second run of the same command stopped during warm-up, with back-to-back captures of 2 scheduler steps and `record_shapes`. The first column is the mean of 4 chunks captured in the 10 s after warm-up began (16,139 pooled index keys on average, about 65,000 tokens of context). The second is the mean of 9 chunks captured from 20 s to 45 s into AIPerf's cache-pressure warm-up (109,480 pooled index keys on average, about 438,000 tokens of context).

| Component | MI355X kernel | 65K context ms | % of chunk | 438K context ms | % of chunk |
| --- | --- | ---: | ---: | ---: | ---: |
| Sparse MLA | Triton `_sparse_mla_fwd_split_dim_kernel` | 40.1 | 9.9% | 39.9 | 7.7% |
| DSA top-k | `topk_mode_1::topk_ragged_kpool_kernel` | 6.7 | 1.6% | 31.1 | 6.0% |
| DSA MQA logits | Gluon `_gluon_fp8_mqa_logits_kernel` | 11.1 | 2.7% | 89.9 | 17.4% |
| DSA prep/store + misc | `fast_hadamard_transform_kernel`, `_gather_index_k_scale_prefix_into_kernel`, `set_mla_kv_buffer_fp8_quant_kernel`, k-pool assemble and layout kernels | 3.0 | 0.7% | 3.6 | 0.7% |
| **Attention subtotal** | | **60.9** | **15.0%** | **164.5** | **31.8%** |
| MoE gate-up (gemm1) | AITER CK block-scale FP8 `kernel_moe_gemm` (64-row blocks, pipeline v1) with fused SiLU-and-mul | 53.9 | 13.3% | 53.4 | 10.3% |
| MoE down (gemm2) | SGLang HIP `down_gemm` (31.6 ms) and `down_reduce_s9` (10.2 ms) of #57120 | 41.8 | 10.3% | 41.7 | 8.1% |
| MoE routing / sort | `opus_moe_sorting`, `grouped_topk_kernel`, `_fused_append_shared_experts_kernel` | 4.0 | 1.0% | 4.0 | 0.8% |
| **MoE subtotal** | | **99.6** | **24.6%** | **99.1** | **19.2%** |
| BF16 GEMM, hipBLASLt | `Cijk_*` (`MT256x256x64` 117 launches, `MT160x128x128` 43, `MT240x256x64` 34, others 50) | 45.2 | 11.1% | 44.8 | 8.7% |
| Dense FP8 GEMM and BF16 cast, Triton | `gemm_kernel_0`, `triton_poi_fused__to_copy_gemm_a16w16_0` | 6.0 | 1.5% | 5.9 | 1.1% |
| FP8 activation quant | AITER `dynamic_per_group_scaled_quant` | 3.4 | 0.8% | 3.4 | 0.7% |
| Fused norm + FP8 quant | `_fused_flatten_fp8_group_quant_kernel`, `add_rmsnorm_quant_kernel`, `act_quant_kernel`, layer norm | 3.6 | 0.9% | 3.6 | 0.7% |
| KDA state/output | HIP chunked prefill `kda_intra_kernel` and `kda_recur_*` | 10.9 | 2.7% | 10.8 | 2.1% |
| Causal convolution | `_causal_conv1d_fwd_kernel` | 3.9 | 1.0% | 3.8 | 0.7% |
| KDA gated RMSNorm | `layer_norm_gated_fwd_kernel` | 1.4 | 0.4% | 1.4 | 0.3% |
| **Dense/KDA subtotal** | | **74.3** | **18.3%** | **73.7** | **14.3%** |
| All-reduce | RCCL `ncclDevKernel_Generic_1` | 120.3 | 29.7% | 118.9 | 23.0% |
| mHC pre RMSNorm | `mhc_pre_big_fuse_rmsnorm_kernel` | 10.3 | 2.5% | 10.3 | 2.0% |
| mHC post | `mhc_post_kernel` | 16.8 | 4.1% | 16.7 | 3.2% |
| mHC pre sqrsum | `mhc_pre_gemm_sqrsum_kernel` | 14.6 | 3.6% | 14.7 | 2.8% |
| Other | PyTorch elementwise and index kernels, DtoD copies, fills, embedding, misc | 8.7 | 2.1% | 18.7 | 3.6% |
| **Communication/norm subtotal** | | **170.7** | **42.1%** | **179.2** | **34.7%** |
| **TOTAL** | | **405.5** | **100.0%** | **516.5** | **100.0%** |
| Wall time of the chunk | | 408.0 | | 519.8 | |
| Kernel launches | | 2,242 | | 2,484 | |

The monokernel does not run in prefill: neither column has a `g53w` launch. Without `--enable-amd-monokernel` the same procedure measured 405.7 ms at 15,834 pooled index keys and 518.7 ms at 117,980.

DSA MQA logits and DSA top-k run 18 launches each per chunk at 65K context and 77 at 438K: the FP32 logits of 16,384 rows are scored in row slices that fit a budget of about 1 GB (`SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04` of free memory), one slice per layer at short context and up to eight at long context. All four TP ranks score the same 16,384 rows; the indexer row split of #52764 covers decode and VERIFY only.

The all-reduce runs 94 launches per chunk through RCCL: a 16,384-token BF16 tensor is 128 MiB, above the AITER custom all-reduce's 64 MiB cutoff.

The hipBLASLt GEMMs of a 16,384-token chunk run 244 launches: `MT240x256x64` (34 launches, 22.5 ms), `MT256x256x64` (117 launches, 17.0 ms), `MT160x128x128` (43 launches, 2.6 ms), `MT256x256x32` (12 launches, 1.5 ms), `MT128x64x128` (24 launches, 0.9 ms) and `MT32x64x128` (12 launches, 0.7 ms). They are the BF16 projections of KDA, MLA, DSA and the MoE router; AITER's tuned BF16 table has no row for these shapes at prefill sizes and falls back to torch.

In the 22 chunks of 1,054 to 2,322 tokens captured in the measured-phase run (1,722 tokens and 70.9 ms GPU-busy on average, graph replay), the two MoE GEMM stages take 21.6 ms (30.5%), the AITER custom all-reduce `cross_device_reduce_2stage` 13.9 ms (19.6%), hipBLASLt BF16 GEMMs 7.2 ms (10.2%), sparse MLA 4.5 ms (6.4%) and MQA logits 3.5 ms (4.9%). Chunks below 4,096 tokens keep AITER's down kernel.

Prefill batches logged between the start of the measured phase and the last capture of the measured-phase run (594 TP0 batches, 2,679,997 new tokens, 67,152,896 cached tokens): chunks above 8,192 tokens are 20.0% of batches and 63.5% of new tokens; chunks of 2,561-8,192 tokens are 23.2% of batches and 22.8% of new tokens; chunks up to 2,560 tokens are 56.7% of batches and 13.8% of new tokens and all replay a CUDA graph.

Raw artifacts of the EXTEND table are under `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono` on `smci355-ccs-aus-m12-17` (`torch_profile_prefill`, captures `a1`-`a5` and `b1`-`b10`).
