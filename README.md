# v6.32.8 — Deadline-first adaptive multimodal execution

- Preserves the absolute synchronous transaction deadline from v6.32.7.
- Adds adaptive Qwen3-VL maxPixels budgeting in DEADLINE_FIRST mode.
- GPU and CPU-only use different conservative visual budgets.
- The model-configured maxPixels remains a hard upper bound.
- Re-evaluates remaining budget before every image in a multi-image request.
- Does not change MMProj residency or multi-image request scoping.
