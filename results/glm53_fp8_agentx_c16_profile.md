# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (FP8 stack with the monokernel wide launch, 20261208 image)

GPU-busy ms/decode iteration (draft steps, VERIFY, draft extend) at a VERIFY batch of 9-10 requests, TP0 trace (n_iter=492), graphs-on, AgentX concurrency 16 measured phase, 1,370 back-to-back captures of 3 scheduler steps (`/start_profile`, CPU and GPU activities) taken 5 min to 15 min into the measured phase, `RM/glm53-flash-fp8-agentx-stack` `173ef35828` (upstream main `f0707d2d2e` plus #41615, #48806, #53959, #54755, #55165, #56111, #51128, #52764, #52765, #57120, with the draft `lm_head` kept in BF16) run from `/sgl-workspace/squidward` in `macui-glm53-fp8-agentx` on `smci355-ccs-aus-m12-17`, AITER `09497204a2`, FlyDSL 0.5.0, with `--enable-amd-monokernel` and the monokernel of sgl-amd-mono#329 (`3716c4919c`: sgl-amd-mono main `f7dbb64e7a` plus sgl-amd-mono #186 and #268) from `/sgl-workspace/sgl-amd-mono-fp8-wide`; `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_SIMULATE_ACC_LEN=3.6`, `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04`. MI355X image `rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208`, model `zai-org/GLM-5.3-Flash` snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e` (block-128 FP8, no `--quantization`), TP4 on GPUs 0-3, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, no HiCache.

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

## Monokernel

| Component | MI355X kernel | MI355X ms | % of total | Launches |
| --- | --- | ---: | ---: | ---: |
| Wide layer launch, layer body | FlyDSL `g53w_layer_r72_t6_tp4_s1_iw1_route_t11_b1` | 2.79 | 16.9% | 31 |
| Wide layer launch, seams of the DSA layers | `g53w_layer_r72_t6_tp4_s1_iw1_route_t11_b0` (11 launches), `g53w_layer_r72_t6_tp4_s1_iw1_agate_*_b0` (11) | 0.59 | 3.6% | 22 |
| **Monokernel subtotal** | | **3.38** | **20.5%** | **53** |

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

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_profile_mono` on `smci355-ccs-aus-m12-17`.

## Decode iteration with and without the monokernel

ms per decode iteration. Without: the stack at `b50f9511f8` without `--enable-amd-monokernel`, same capture procedure.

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

| VERIFY batch (requests) | Iterations, with | Without | With | MoE GEMMs, with | Wide launch, with |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 610 | 8.64 | 8.69 | 2.01 | - |
| 2 | 532 | 10.11 | 10.20 | 3.12 | - |
| 3 | 577 | 11.59 | 10.67 | 3.93 | 2.49 |
| 4 | 417 | 12.61 | 11.51 | 4.48 | 2.55 |
| 5-8 | 1,120 | 14.86 | 13.94 | 6.08 | 2.93 |
| 9-10 | 492 | 17.57 | 16.59 | 7.72 | 3.38 |
| 11 | 165 | 18.87 | 17.33 | 8.31 | 3.43 |

## Decode — VERIFY batch of 1 request

ms per decode iteration, TP0 trace, graphs-on, 610 iterations. The wide launch does not run at 1 request.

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

## EXTEND — 16,384-token prefill chunks, TP4

ms per prefill chunk at batch size 1, TP0 trace, eager, back-to-back captures of 2 scheduler steps during warm-up. First column: 4 chunks at 16,139 pooled index keys (about 65,000 tokens of context). Second: 9 chunks at 109,480 pooled index keys (about 438,000 tokens).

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

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono` on `smci355-ccs-aus-m12-17`.

## Tried and failed horribly

Do not retry.

### Unquantised quick all-reduce for prefill (`ROCM_QUICK_REDUCE_QUANTIZATION=FP`)

Slower than RCCL in both modes. ms of all-reduce per 16,384-token prefill chunk (94 launches), same procedure as the EXTEND table.

| All-reduce | Host | Short context | Long context |
| --- | --- | ---: | ---: |
| RCCL `ncclDevKernel_Generic_1` (current) | m12-17 | 120.3 | 118.9 |
| Quick all-reduce, BF16 kernels (`ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0`) | m12-17 | 126.7 | 125.7 |
| RCCL `ncclDevKernel_Generic_1` (current) | m15-21 | 119.4 | 120.6 |
| Quick all-reduce, FP16 kernels (`ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=1`) | m15-21 | 128.8 | 128.4 |

Raw artifacts: `/data2/macui/glm53_fp8_stack/agentx_c16_prefill_mono_qrfp` on `smci355-ccs-aus-m12-17`; `agentx_c16_prefill_mono_m15` and `agentx_c16_prefill_mono_qrfp16_m15` on `smci355-ccs-aus-m15-21`.

### Prefill indexer row split across TP ranks (port of #43619, `SGLANG_DSA_INDEXER_ROW_SPLIT_MIN_ELEMS=134217728`)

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

### Packed BF16 mHC pre GEMM (mHC part of #48303) on block FP8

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

### Tuned BF16 GEMM rows for prefill shapes (in-tree AITER rows)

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

### Prefill-decode interval (`--prefill-decode-interval 4`)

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

### EAGLE post-verify CUDA graphs on ROCm (`SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH` and four verify glue switches)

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
