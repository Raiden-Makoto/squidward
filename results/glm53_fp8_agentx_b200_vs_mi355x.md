# GLM-5.3-Flash FP8 AgentX — B200 (TP8) and MI355X (TP4), c16 / c32 / c48

- B200: 8 GPUs, TP8, `lmsysorg/sglang:v1.0.0-cu130`, InferenceX `b200-fp8-mtp` recipe.
- MI355X: 4 GPUs, TP4, integration stack with the monokernel (sgl-amd-mono#329). c16: stack `c99825f0d3` with #329's launch sort; c32 and c48: stack `173ef35828`, before the sort.
- Both: MTP5, FP8 KV, acceptance length 3.6, one 3,600 s run per point. Bold = MI355X ahead.

| Metric | B200 c16 | MI355X c16 | B200 c32 | MI355X c32 | B200 c48 | MI355X c48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P90 interactivity (tok/s/user) | 233.7 | 214.9 | 106.0 | **124.7** | 61.4 | **84.2** |
| ITL p90 (ms) | 4.28 | 4.65 | 9.43 | **8.01** | 16.28 | **11.86** |
| TTFT mean (s) | 0.420 | **0.294** | 1.495 | **0.550** | 2.253 | **0.645** |
| TTFT p50 (s) | 0.198 | **0.154** | 0.353 | **0.250** | 0.416 | **0.278** |
| TTFT p90 (s) | 0.778 | **0.620** | 3.114 | **0.827** | 4.312 | **1.046** |
| E2E latency mean (s) | 3.42 | 3.58 | 7.50 | **5.98** | 11.17 | **8.80** |
| E2E latency p90 (s) | 7.89 | 8.37 | 17.68 | **14.42** | 25.92 | **20.68** |
| Total tok/s, all GPUs | 114,679 | 114,045 | 214,196 | **227,496** | 260,831 | **286,988** |
| Measured requests | 2,658 | 2,655 | 4,438 | **4,627** | 6,102 | **6,820** |

Raw artifacts: `/home/macui/glm53_fp8_b200_results_20261214` on `hungry-hippo-fin-03-5`; `/data2/macui/glm53_fp8_stack/agentx_c16_base_1216_m15` on `smci355-ccs-aus-m15-21` (c16) and `/data2/macui/glm53_fp8_stack/agentx_c{32,48}_e2e_mono` on `smci355-ccs-aus-m12-17`.
