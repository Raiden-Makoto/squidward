# GLM-5.3-Flash FP8 AgentX — c16, TP4 — MI355X (profile of the FP8 stack)

TP0 traces from one AgentX concurrency-16 run on four MI355X/gfx950 GPUs with
`rocm/sgl-dev:v1.0.0-rocm724-mi35x-20261208` and `zai-org/GLM-5.3-Flash`
(block-128 FP8 checkpoint).

## Configuration

| Field | Value |
| --- | --- |
| SGLang source | `0cec857c7e`: upstream main of 2026-12-09 (`f0707d2d2e`) plus #41615, #48806, #53959, #54755, #55165, #56111 |
| AITER | `09497204a2` (image), FlyDSL 0.5.0 |
| sgl-amd-mono | `f7dbb64e7a` (image); monokernel not enabled |
| Model | `zai-org/GLM-5.3-Flash`, snapshot `03eb5366286afd40d2221b1d9c63a6dd1ba4832e`, quantization resolved from the checkpoint (no `--quantization`) |
| Serving | TP4 on GPUs 0-3, MTP 5 steps (6 draft tokens), top-k 1, FP8 E4M3 KV, Triton DSA, BF16 KDA state, ReplaySSM, chunked prefill 16,384, mamba ratio 0.5, memory fraction 0.85, 32 max running requests, no HiCache, breakable prefill graphs up to 2,560 tokens, hybrid cache checkpoints level 3 |
| Acceptance | simulated at the golden length 3.6 with real draft tokens (`match-expected`); logged mean 3.60 |
| All-reduce | `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `AITER_QUICK_REDUCE_QUANTIZATION=NONE` |
| Workload | AgentX concurrency 16, measured phase; 745 chat requests returned 200, 0 other, 0 scheduler exceptions |
| Captures | six, 40 scheduler steps each, CPU and GPU activities, 5 min 03 s to 15 min 01 s into the measured phase, two minutes apart |
| Hardware | MI355X/gfx950, host m12-17 |

Component time is GPU-busy time, attributed without double counting: a kernel
record runs from dispatch to completion, so a kernel queued behind another is
charged only the time after the previous completion. Component values sum to
the GPU-busy time. An iteration is one GPU-side `scheduler.run_batch` window.

## Decode timing

225 decode iterations (draft steps, VERIFY, draft extend). Values are means per
iteration. A VERIFY batch of N requests is 6N rows. The observed 9-16 bucket
holds batches of 9 and 10 requests.

| Metric | 1 request | 2 requests | 3-4 requests | 5-8 requests | 9-10 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Captures | 6 | 4, 5 | 3 | 2, 3 | 1, 2 |
| Iterations | 38 | 76 | 8 | 50 | 53 |
| Wall time per iteration (ms) | 9.60 | 11.26 | 12.90 | 16.22 | 22.47 |
| GPU-busy per iteration (ms) | 9.51 | 11.19 | 12.80 | 16.12 | 22.38 |
| GPU idle inside the iteration (ms) | 0.09 | 0.07 | 0.10 | 0.09 | 0.09 |
| Kernel launches per iteration | 1,261 | 1,269 | 1,444 | 1,486 | 1,491 |
| Draft stage (ms) | 1.42 | 1.45 | 1.49 | 1.61 | 1.83 |
| Verify stage (ms) | 7.36 | 8.91 | 10.40 | 13.49 | 19.27 |
| Draft-extend stage (ms) | 0.50 | 0.57 | 0.64 | 0.72 | 0.89 |

| Component | 1 request (ms) | Share | Launches | 2 requests (ms) | Share | Launches | 3-4 requests (ms) | Share | Launches | 5-8 requests (ms) | Share | Launches | 9-10 requests (ms) | Share | Launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 MoE GEMM (routed experts, block-scale) | 2.100 | 22.1% | 94 | 3.221 | 28.8% | 94 | 4.003 | 31.3% | 94 | 6.425 | 39.8% | 94 | 11.469 | 51.2% | 94 |
| BF16 GEMM (hipBLASLt, AITER `hgemm`, Triton A16W16) | 1.631 | 17.2% | 176 | 1.682 | 15.0% | 178 | 2.152 | 16.8% | 220 | 2.279 | 14.1% | 223 | 2.410 | 10.8% | 217 |
| mHC | 1.065 | 11.2% | 225 | 1.051 | 9.4% | 225 | 1.262 | 9.9% | 270 | 1.300 | 8.1% | 270 | 1.358 | 6.1% | 270 |
| Custom all-reduce, all-gather | 0.959 | 10.1% | 112 | 0.952 | 8.5% | 112 | 0.989 | 7.7% | 112 | 1.177 | 7.3% | 112 | 1.455 | 6.5% | 112 |
| FP8 quant and norm | 0.768 | 8.1% | 176 | 0.778 | 7.0% | 176 | 0.769 | 6.0% | 176 | 0.771 | 4.8% | 176 | 0.783 | 3.5% | 176 |
| FP8 GEMM (block-scale, dense) | 0.608 | 6.4% | 64 | 0.585 | 5.2% | 64 | 0.596 | 4.7% | 64 | 0.603 | 3.7% | 64 | 0.630 | 2.8% | 64 |
| KDA | 0.402 | 4.2% | 71 | 0.415 | 3.7% | 71 | 0.455 | 3.6% | 71 | 0.522 | 3.2% | 71 | 0.643 | 2.9% | 71 |
| MoE router, shared-expert append | 0.390 | 4.1% | 47 | 0.526 | 4.7% | 47 | 0.441 | 3.4% | 89 | 0.439 | 2.7% | 89 | 0.437 | 2.0% | 89 |
| PyTorch elementwise and index kernels | 0.250 | 2.6% | 58 | 0.288 | 2.6% | 66 | 0.477 | 3.7% | 109 | 0.484 | 3.0% | 108 | 0.506 | 2.3% | 108 |
| DSA top-k | 0.151 | 1.6% | 12 | 0.351 | 3.1% | 12 | 0.218 | 1.7% | 12 | 0.312 | 1.9% | 12 | 0.443 | 2.0% | 12 |
| Sparse MLA | 0.213 | 2.2% | 32 | 0.244 | 2.2% | 32 | 0.306 | 2.4% | 32 | 0.361 | 2.2% | 32 | 0.449 | 2.0% | 32 |
| MoE sort | 0.215 | 2.3% | 47 | 0.216 | 1.9% | 47 | 0.224 | 1.8% | 47 | 0.392 | 2.4% | 89 | 0.402 | 1.8% | 90 |
| DSA MQA logits | 0.063 | 0.7% | 13 | 0.186 | 1.7% | 13 | 0.177 | 1.4% | 13 | 0.288 | 1.8% | 13 | 0.512 | 2.3% | 13 |
| Memcpy, fill | 0.193 | 2.0% | 41 | 0.182 | 1.6% | 41 | 0.196 | 1.5% | 43 | 0.200 | 1.2% | 42 | 0.241 | 1.1% | 54 |
| Cache and metadata bookkeeping | 0.125 | 1.3% | 26 | 0.139 | 1.2% | 26 | 0.153 | 1.2% | 26 | 0.182 | 1.1% | 26 | 0.245 | 1.1% | 26 |
| DSA indexer front (k-pool write, Hadamard) | 0.124 | 1.3% | 15 | 0.129 | 1.2% | 15 | 0.134 | 1.0% | 15 | 0.133 | 0.8% | 15 | 0.138 | 0.6% | 15 |
| Sampling (softmax, argmax, draft top-1) | 0.066 | 0.7% | 13 | 0.071 | 0.6% | 13 | 0.076 | 0.6% | 13 | 0.081 | 0.5% | 13 | 0.095 | 0.4% | 13 |
| KV cache store (FP8 quant) | 0.068 | 0.7% | 16 | 0.070 | 0.6% | 16 | 0.069 | 0.5% | 16 | 0.069 | 0.4% | 16 | 0.069 | 0.3% | 16 |
| Other | 0.058 | 0.6% | 12 | 0.048 | 0.4% | 10 | 0.050 | 0.4% | 11 | 0.049 | 0.3% | 10 | 0.038 | 0.2% | 8 |

Decode batch sizes logged between the start of the measured phase and the last
capture (1,400 TP0 decode log lines): 1 request 40.8%, 2 requests 19.4%,
3-4 requests 20.1%, 5-8 requests 13.0%, 9-16 requests 6.7%, 17-32 requests 0%.

Decode is 89.2% of the captured time (3,326 of 3,728 ms over the six captures)
and EXTEND is 10.5% (392 ms).

### Routed-expert GEMM in VERIFY

The 42 MoE layers launch the AITER CK block-scale MoE GEMM twice each (gate-up
and down), 84 launches per VERIFY.

| VERIFY batch | Rows | Kernel | Mean per launch (us) | Per iteration (ms) |
| --- | ---: | --- | ---: | ---: |
| 1 request | 6 | `ck::kernel_moe_gemm` | 22.9 | 1.927 |
| 2 requests | 12 | `ck::kernel_moe_gemm` | 35.7 | 2.995 |
| 3-4 requests | 18-24 | `ck::kernel_moe_gemm` | 44.0 | 3.698 |
| 5-8 requests | 30-48 | `ck::kernel_moe_gemm` (54.3 us) and `ck::kernel_moe_gemm_2lds` (96.0 us) | 71.8 | 6.030 |
| 9-10 requests | 54-60 | `ck::kernel_moe_gemm_2lds` | 129.4 | 10.869 |

### Other per-layer kernels in VERIFY

Per-launch time of these kernels does not depend on the batch size.

| Kernel | Launches per VERIFY | Mean per launch (us) | Per iteration (ms) |
| --- | ---: | ---: | ---: |
| Custom all-reduce (`lamportAllReduce[TwoShot]WaveSplit`) | 91 | 8.1-12.3 | 0.73-1.12 |
| `dynamic_per_group_scaled_quant_kernel` (FP8 activation quant) | 84 | 4.6 | 0.39 |
| MoE router (`smallm_router_glm` at 1-2 requests, `grouped_topk_kernel` above) | 42 | 5.6-11.9 | 0.23-0.50 |
| MoE sort (`_moe_sorting_small_kernel_sorted` up to 4 requests, two `opus_moe_sorting` phases above) | 42-84 | 4.1-4.8 | 0.19-0.37 |
| `_fused_append_shared_experts_kernel` (3 requests and above) | 42 | 4.1-4.3 | 0.17-0.18 |
| BF16-to-FP32 copy (`bfloat16tofloat32_copy_kernel`, 3 requests and above) | 42 | 4.2-4.4 | 0.18-0.19 |
| mHC (`mhc_pre_big_fuse_rmsnorm`, `mhc_pre_gemm_sqrsum`, `mhc_post`; plus `mhc_gram::produce`/`finish` at 1-2 requests) | 225-270 | 4.4-5.9 | 1.05-1.36 |
| KDA verify (`kda_verify_t6_*`) | 34 | 6.8-11.2 | 0.23-0.38 |

## EXTEND timing

Four prefill chunks from the measured-phase captures (batch size 1), and two
16,384-token chunks from a 3-step capture taken during warm-up with an empty
prefix cache. Share is of the chunk's GPU-busy time.

| Metric | 859 tokens | 1,071 and 2,550 tokens | 5,246 tokens | 16,384 tokens (warm-up) |
| --- | ---: | ---: | ---: | ---: |
| Chunks | 1 | 2 | 1 | 2 |
| Wall time per chunk (ms) | 51.17 | 83.56 | 173.21 | 592.79 |
| GPU-busy per chunk (ms) | 50.44 | 75.65 | 171.44 | 588.37 |
| Kernel launches per chunk | 2,026 | 2,094 | 2,254 | 2,481 |
| GPU-busy per 1,000 tokens (ms) | 58.71 | 41.78 | 32.68 | 35.91 |

| Component | 859 tokens (ms) | Share | Launches | 1,071 and 2,550 tokens (ms) | Share | Launches | 5,246 tokens (ms) | Share | Launches | 16,384 tokens (ms) | Share | Launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 MoE GEMM (routed experts, block-scale) | 18.577 | 36.8% | 86 | 24.376 | 32.2% | 86 | 45.934 | 26.8% | 86 | 125.022 | 21.2% | 86 |
| Custom all-reduce (`cross_device_reduce_2stage`) | 9.058 | 18.0% | 96 | 15.415 | 20.4% | 96 | 41.759 | 24.4% | 96 | < 2.4 | < 0.4% | - |
| RCCL all-reduce | < 0.2 | < 0.4% | - | < 0.3 | < 0.4% | - | < 0.7 | < 0.4% | - | 116.752 | 19.8% | 94 |
| BF16 GEMM (hipBLASLt, AITER `hgemm`, Triton A16W16) | 4.689 | 9.3% | 232 | 8.192 | 10.8% | 255 | 20.253 | 11.8% | 264 | 47.531 | 8.1% | 264 |
| mHC | 3.329 | 6.6% | 270 | 5.987 | 7.9% | 270 | 14.743 | 8.6% | 270 | 42.059 | 7.1% | 270 |
| Sparse MLA | 2.414 | 4.8% | 12 | 4.550 | 6.0% | 12 | 13.564 | 7.9% | 12 | 39.771 | 6.8% | 12 |
| DSA MQA logits | 1.877 | 3.7% | 12 | 3.102 | 4.1% | 12 | 10.896 | 6.4% | 12 | 118.630 | 20.2% | 96 |
| KDA | 2.808 | 5.6% | 204 | 4.114 | 5.4% | 204 | 6.400 | 3.7% | 204 | 16.327 | 2.8% | 204 |
| PyTorch elementwise and index kernels | 2.118 | 4.2% | 448 | 2.826 | 3.7% | 470 | 3.807 | 2.2% | 629 | 5.723 | 1.0% | 577 |
| DSA top-k | 0.677 | 1.3% | 12 | 1.298 | 1.7% | 12 | 4.198 | 2.4% | 12 | 41.725 | 7.1% | 96 |
| Memcpy, fill | 0.904 | 1.8% | 159 | 1.486 | 2.0% | 160 | 2.795 | 1.6% | 163 | 16.365 | 2.8% | 282 |
| FP8 quant and norm | 0.890 | 1.8% | 156 | 1.233 | 1.6% | 156 | 2.625 | 1.5% | 156 | 7.538 | 1.3% | 156 |
| MoE sort | 0.620 | 1.2% | 86 | 0.831 | 1.1% | 129 | 1.435 | 0.8% | 172 | 2.703 | 0.5% | 172 |
| FP8 GEMM (block-scale, dense) | 1.125 | 2.2% | 44 | 0.580 | 0.8% | 21 | 0.845 | 0.5% | 12 | 2.428 | 0.4% | 12 |
| DSA indexer front (k-pool build, Hadamard, index gather) | 0.517 | 1.0% | 50 | 0.713 | 0.9% | 50 | 1.110 | 0.6% | 50 | 3.330 | 0.6% | 38 |
| MoE router, shared-expert append | 0.425 | 0.8% | 85 | 0.470 | 0.6% | 85 | 0.649 | 0.4% | 85 | < 2.4 | < 0.4% | - |

Prefill batches logged between the start of the measured phase and the last
capture (584 TP0 batches, 2,590,016 new tokens, 67,760,896 cached tokens):

| New tokens per batch | Share of batches | Share of new tokens | Replayed from a CUDA graph |
| --- | ---: | ---: | ---: |
| 1-256 | 2.6% | 0.1% | 100% |
| 257-1,024 | 28.3% | 3.8% | 100% |
| 1,025-2,560 | 25.5% | 9.7% | 100% |
| 2,561-8,192 | 24.5% | 25.1% | 0% |
| 8,193-16,384 | 19.2% | 61.3% | 0% |

## Suboptimal areas

Ordered by the time they take in this workload. The MXFP4 reference is the
concurrency-64 profile of 2026-11-29 (`amd/GLM-5.3-Flash-Quark-MXFP4`, image
`rocm/sgl-dev:v0.5.23-rocm724-mi35x-20261102`, a different stack), quoted only
for scale.

1. **FP8 routed-expert GEMM, VERIFY.** 22.1% of a decode iteration at 1 request
   and 51.2% at 9-10 requests. It is the only decode component that grows with
   the batch: of the 12.87 ms between a 1-request and a 9-10-request iteration,
   9.37 ms is this kernel. At 54-60 rows a launch takes 129.4 us; the MXFP4
   expert stages took 64.6 us per launch at 108-114 rows (5.43 ms per iteration
   at 18-19 requests), about one quarter of the time per row. The stack has no
   small-batch kernel for block-128 FP8 experts on gfx950; the generic CK
   kernel switches from `kernel_moe_gemm` to `kernel_moe_gemm_2lds` between 4
   and 9 requests and the per-launch time rises from 44.0 to 129.4 us.
2. **FP8 routed-expert GEMM, EXTEND.** The largest prefill component at every
   chunk size: 18.6 ms (36.8%) at 859 tokens, 45.9 ms (26.8%) at 5,246 tokens,
   125.0 ms (21.2%) at 16,384 tokens. The MXFP4 expert stages took 38.75 ms at
   16,384 tokens.
3. **Fixed per-layer launch cost at 1-2 requests.** 60.2% of decode batches hold
   1 or 2 requests. Such an iteration takes 9.6-11.3 ms in about 1,265
   launches, and 7.4-8.0 ms of it is not the expert GEMM: BF16 GEMMs 1.63-1.68
   ms in 176-178 launches, mHC 1.05-1.07 ms in 225 launches, custom all-reduce
   0.95-0.96 ms in 112 launches, FP8 quant and norm 0.77-0.78 ms in 176
   launches, dense FP8 GEMM 0.59-0.61 ms in 64 launches. The monokernel, which
   runs a KDA and MoE layer as one launch, is off in this run
   (`enable_amd_monokernel=False`).
4. **MoE front, one launch per step per layer.** Activation quant (84 launches),
   router (42), sort (42-84), shared-expert append (42) and a BF16-to-FP32 copy
   (42) run as separate launches around the expert GEMM: 0.94-1.36 ms per
   decode iteration in 168-294 launches.
5. **All-reduce in prefill.** With quantized quick-reduce disabled, the custom
   two-stage all-reduce takes 18.0-24.4% of a 859 to 5,246-token chunk (9.1-41.8
   ms in 96 launches). A 16,384-token chunk goes through RCCL instead: 116.8 ms
   (19.8%) in 94 launches. The MXFP4 profile ran FlyDSL INT4 QuickReduce there
   in 38.1 ms.
6. **DSA indexer in 16,384-token chunks.** MQA logits run in 96 launches (8 per
   DSA layer) for 118.6 ms (20.2%) and top-k in 96 launches for 41.7 ms (7.1%);
   in chunks up to 5,246 tokens both run 12 launches (1.9-10.9 ms and 0.7-4.2
   ms). Memcpy and fill add 16.4 ms (2.8%); the largest fills are float fills
   of a 2,059 x 136,448 tensor. Chunks above 8,192 tokens carry 61.3% of new
   prefill tokens.
7. **mHC.** 225-270 launches per decode iteration for 1.05-1.36 ms (6.1-11.2%),
   and 270 launches per prefill chunk for 3.3-42.1 ms (6.6-8.6%).

Not limiting in this run: the GPU is busy for 99% of every decode iteration
(0.07-0.10 ms idle), sampling takes 0.07-0.10 ms, and the three DSA stages
together (MQA logits, top-k, sparse MLA) take 0.43-1.40 ms per decode
iteration.

## Profiler skill triage

`llm-torch-profiler-analysis` single-trace triage on captures 1 and 6 (TP0)
ranks the same kernels first (`ck::kernel_moe_gemm[_2lds]`, the custom
all-reduce, `hgemm_bf16`, mHC, MQA logits). Its overlap table has no row at or
above 1.0%. Its fuse table matches four catalog patterns by kernel name, and
none of them applies to this model: the two MoE gate patterns count the DSA
top-k kernel (`topk_main_kernel`) as MoE gating, the indexed K-cache store
pattern counts the MoE activation quant and a Triton BF16 GEMM, and the RoPE
pattern counts the expert GEMM (the model has no RoPE dimensions).

## Artifacts

`/data2/macui/glm53_fp8_stack/agentx_c16_profile/torch_profile` holds the 24
trace files (six captures, four ranks), `torch_profile_check` the four warm-up
traces, and `analysis` the per-iteration tables.
