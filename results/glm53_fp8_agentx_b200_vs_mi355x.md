# GLM-5.3-Flash FP8 AgentX — B200 (TP8) and MI355X (TP4), c16 / c32 / c48

One 3,600 s run per point, MTP 5 steps with 6 draft tokens, FP8 E4M3 KV, simulated acceptance length 3.6. B200: `hungry-hippo-fin-03-5`, 8 GPUs, TP8, `lmsysorg/sglang:v1.0.0-cu130` (SGLang `168f85b3a1`), InferenceX `5e77d54f62` recipe `glm5.3flash/sglang/b200-fp8-mtp/agentic.yaml` (concurrency 48 with `--enable-hierarchical-cache`), `agentx-harness` 1.0.14, December 15 00:42-04:19 UTC. MI355X: `smci355-ccs-aus-m12-17`, 4 GPUs, TP4, stack `173ef35828` with `--enable-amd-monokernel` (sgl-amd-mono#329), InferenceX `bee3405ca` with `utils/aiperf` `754356e9`, December 11.

| Metric | B200 c16 | MI355X c16 | B200 c32 | MI355X c32 | B200 c48 | MI355X c48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P90 interactivity (tok/s/user) | 233.7 | 208.4 | 106.0 | 124.7 | 61.4 | 84.2 |
| P50 interactivity (tok/s/user) | 350.7 | 310.4 | 241.2 | 216.5 | 162.0 | 144.9 |
| ITL p50 (ms) | 2.85 | 3.22 | 4.15 | 4.62 | 6.17 | 6.89 |
| ITL p90 (ms) | 4.28 | 4.80 | 9.43 | 8.01 | 16.28 | 11.86 |
| TTFT mean (s) | 0.420 | 0.308 | 1.495 | 0.550 | 2.253 | 0.645 |
| TTFT p50 (s) | 0.198 | 0.156 | 0.353 | 0.250 | 0.416 | 0.278 |
| TTFT p90 (s) | 0.778 | 0.637 | 3.114 | 0.827 | 4.312 | 1.046 |
| E2E latency mean (s) | 3.42 | 3.66 | 7.50 | 5.98 | 11.17 | 8.80 |
| E2E latency p90 (s) | 7.89 | 8.45 | 17.68 | 14.42 | 25.92 | 20.68 |
| Total tok/s, all GPUs | 114,679 | 113,640 | 214,196 | 227,496 | 260,831 | 286,988 |
| Total tok/s per GPU | 14,335 | 28,410 | 26,775 | 56,874 | 32,604 | 71,747 |
| Measured requests | 2,658 | 2,648 | 4,438 | 4,627 | 6,102 | 6,820 |
| Client errors (empty response) | 2 | 2 | 1 | 1 | 1 | 1 |

Raw artifacts: `/home/macui/glm53_fp8_b200_results_20261214` (shared) and `/mnt/local_disk/home/macui/glm53_fp8_b200` on `hungry-hippo-fin-03-5`; `/data2/macui/glm53_fp8_stack/agentx_c{16,32,48}_e2e_mono` on `smci355-ccs-aus-m12-17`.
