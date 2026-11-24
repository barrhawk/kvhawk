# 3-Model Frontier A/B Results (`867aebc` Hybrid-Router Baseline on `1,219` Linux Headers)

Archived from the 12-task, 3-model evaluation comparing vanilla baseline exploration (`arm0_vanilla`) against KVHawk `hybrid_cpu` (`arm1_5_hybrid_router`).

| Frontier Model | Tasks | Base Files | `arm0_vanilla` Pass@1 | `arm1_5_hybrid_router` Pass@1 | Vanilla Stale | Hybrid Stale | Median Cache-Read (Vanilla -> Hybrid) | Median Wall-Clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Gemini 4 Hydrogen | 12 | 1219 | 83.33% | **100.00%** | 0.00% | 0.00% | 59,407 -> 34,094 | 14.00s -> 12.10s |
| Claude Sonnet 5.5 | 12 | 1219 | 83.33% | **100.00%** | 0.00% | 0.00% | 65,871 -> 52,248 | 9.96s -> 9.54s |
| GPT-OSS 120B | 12 | 1219 | 50.00% | **75.00%** | 16.67% | 0.00% | 376,864 -> 42,880 | 55.00s -> 10.19s |
