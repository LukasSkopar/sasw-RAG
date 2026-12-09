# RAG benchmark summary

- Run: `2026-12-01_10-35-03`
- Script version: `1.0.0`
- Started: 2026-12-01T10:35:03Z
- Finished: 2026-12-01T11:56:42Z
- Status: **completed**
- iGPU allocation: **4.0 GB** (source: `/sys/class/drm/card1/device/mem_info_vram_total`)
- CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics
- System RAM: 27.21 GB
- Models: qwen3:4b, gemma3:4b, llama3.1:8b-instruct-q4_K_M
- Context sizes: 2048, 4096, 8192
- Retrieved-chunk settings: 4, 6, 8
- Measured logical requests defined: 135
- Measured logical requests completed: 135
- Successful: 135
- Failed: 0
- Warm-up requests excluded: 27

## Executive result

- **135/135 measured API-level requests successful.**
- Failed requests: **0**.
- Strict context-window validity: **NO** (24 rows had input+output > selected context).
- Strict primary output-limit validity: **NO** (45 rows exceeded the 512 primary limit via Qwen fallback).
- The CSV has one row per logical request; retries are recorded in the `attempts`, `first_attempt_error`, `retry_attempt_error` and `retry_succeeded` columns.
- Only successful rows are used for metric statistics.

## Generation speed and timing by model

Speed/time cells are `average / median / min / max` over successful requests.

| Model | Rows | Successful | Generation tok/s | Generation time s | Total app time s | Prompt processing s |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 45 | 45 | 12.91 / 12.71 / 11.64 / 14.70 | 44.66 / 43.98 / 37.09 / 53.51 | 52.22 / 51.44 / 43.87 / 64.68 | 7.38 / 5.82 / 3.27 / 15.14 |
| gemma3:4b | 45 | 45 | 17.35 / 17.44 / 16.08 / 18.43 | 8.01 / 1.20 / 1.08 / 31.32 | 15.99 / 11.45 / 4.44 / 41.71 | 7.85 / 7.31 / 3.21 / 13.94 |
| llama3.1:8b-instruct-q4_K_M | 45 | 45 | 10.10 / 10.15 / 9.50 / 10.57 | 28.44 / 26.60 / 11.54 / 52.07 | 38.78 / 37.70 / 22.40 / 63.98 | 10.18 / 8.42 / 4.40 / 24.42 |

## By model and context size

| Model | Context | n | Gen tok/s | Gen s | Prompt s | Total app s | Input tok | Output tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 2048 | 15 | 12.62 | 44.390 | 5.001 | 49.532 | 2037.3 | 560.1 |
| qwen3:4b | 4096 | 15 | 13.08 | 44.528 | 9.295 | 54.020 | 3646.4 | 580.1 |
| qwen3:4b | 8192 | 15 | 13.04 | 45.052 | 7.842 | 53.096 | 4106.8 | 585.2 |
| gemma3:4b | 2048 | 15 | 17.93 | 3.832 | 4.826 | 8.778 | 906.1 | 66.9 |
| gemma3:4b | 4096 | 15 | 17.32 | 8.285 | 8.946 | 17.370 | 1558.6 | 139.5 |
| gemma3:4b | 8192 | 15 | 16.81 | 11.901 | 9.784 | 21.823 | 1746.3 | 194.7 |
| llama3.1:8b-instruct-q4_K_M | 2048 | 15 | 10.19 | 25.015 | 7.873 | 33.028 | 921.1 | 254.6 |
| llama3.1:8b-instruct-q4_K_M | 4096 | 15 | 10.13 | 28.846 | 12.913 | 41.913 | 1614.1 | 291.9 |
| llama3.1:8b-instruct-q4_K_M | 8192 | 15 | 9.99 | 31.463 | 9.768 | 41.398 | 1816.5 | 313.3 |

## By model and retrieved-chunk setting

| Model | Chunks | n | Gen tok/s | Gen s | Retrieval s | Total app s | Input tok | Output tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 4 | 15 | 13.16 | 43.952 | 0.057 | 53.535 | 2696.4 | 575.7 |
| qwen3:4b | 6 | 15 | 13.05 | 43.655 | 0.060 | 49.080 | 3276.9 | 569.5 |
| qwen3:4b | 8 | 15 | 12.52 | 46.363 | 0.051 | 54.033 | 3817.2 | 580.3 |
| gemma3:4b | 4 | 15 | 17.56 | 6.803 | 0.051 | 14.735 | 1155.5 | 115.9 |
| gemma3:4b | 6 | 15 | 17.37 | 8.236 | 0.052 | 15.407 | 1408.2 | 136.7 |
| gemma3:4b | 8 | 15 | 17.13 | 8.980 | 0.057 | 17.830 | 1647.3 | 148.5 |
| llama3.1:8b-instruct-q4_K_M | 4 | 15 | 10.35 | 27.369 | 0.048 | 40.365 | 1199.0 | 282.7 |
| llama3.1:8b-instruct-q4_K_M | 6 | 15 | 10.09 | 28.345 | 0.045 | 36.308 | 1457.2 | 285.7 |
| llama3.1:8b-instruct-q4_K_M | 8 | 15 | 9.88 | 29.610 | 0.051 | 39.665 | 1695.5 | 291.5 |

## Token and timing statistics

| Model | Avg input | Median input | Avg output | Median output | Avg retrieval s | Median retrieval s | Avg prompt s | Avg total app s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 3263.5 | 3168.0 | 575.2 | 555.0 | 0.056 | 0.053 | 7.379 | 52.216 |
| gemma3:4b | 1403.6 | 1334.0 | 133.7 | 21.0 | 0.053 | 0.051 | 7.852 | 15.991 |
| llama3.1:8b-instruct-q4_K_M | 1450.6 | 1398.0 | 286.6 | 275.0 | 0.048 | 0.046 | 10.185 | 38.780 |

## Effect of retrieved-chunk setting (all models)

| Chunks | n | Gen tok/s | Gen s | Retrieval s | Total app s |
| --- | --- | --- | --- | --- | --- |
| 4 | 45 | 13.69 | 26.041 | 0.052 | 36.212 |
| 6 | 45 | 13.50 | 26.745 | 0.052 | 33.599 |
| 8 | 45 | 13.18 | 28.318 | 0.053 | 37.176 |

Generation time by chunk setting: 4: 26.04 → 6: 26.75 → 8: 28.32 (rastie)

## Effect of context-window size (all models)

| Context | n | Gen tok/s | Gen s | Prompt s | Input tok | Total app s |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 45 | 13.58 | 24.412 | 5.900 | 1288.2 | 30.446 |
| 4096 | 45 | 13.51 | 27.220 | 10.385 | 2273.0 | 37.768 |
| 8192 | 45 | 13.28 | 29.472 | 9.131 | 2556.5 | 38.773 |

Generation speed by context: 2048: 13.58 → 4096: 13.51 → 8192: 13.28 (klesá)

## Fastest and slowest configuration

- Fastest average total application time: **gemma3:4b / context 2048 / chunks 6** — 5.931 s.
- Slowest average total application time: **qwen3:4b / context 4096 / chunks 8** — 58.126 s.

## Context truncation

`context_truncated=true` means the existing prompt packer used fewer chunks or shorter excerpts than the maximum reference pack for the same retrieval. This is expected especially at 2048 tokens.

| Context | Successful rows | Truncated | Not truncated | Avg chunks used in prompt | Input+output > context | Output > primary limit |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 45 | 45 | 0 | 6.00 | 15 | 15 |
| 4096 | 45 | 45 | 0 | 6.00 | 9 | 15 |
| 8192 | 45 | 0 | 45 | 6.00 | 0 | 15 |

`Input+output > context` counts rows where input and output tokens together exceeded the selected context window; `Output > primary limit` counts Qwen fallback rows where the combined output exceeded the project's primary per-context output budget.

## iGPU allocation and Ollama offload

- Detected iGPU allocation: **4.0 GB**.
- Detection source: `/sys/class/drm/card1/device/mem_info_vram_total`.
- Ollama `/api/ps` `size_vram / size` ratio below 0.95 indicates that some model layers were kept outside dedicated VRAM (CPU/shared memory).
- No BIOS, driver, Docker or iGPU allocation setting was changed.

| Model | Avg model size GB | Avg VRAM size GB | Min GPU ratio | Max GPU ratio | Interpretation |
| --- | --- | --- | --- | --- | --- |
| qwen3:4b | 3.09 | 0.00 | 0.00 | 0.00 | CPU-only (0 GiB in VRAM) |
| gemma3:4b | 2.74 | 0.00 | 0.00 | 0.00 | CPU-only (0 GiB in VRAM) |
| llama3.1:8b-instruct-q4_K_M | 5.33 | 0.00 | 0.00 | 0.00 | CPU-only (0 GiB in VRAM) |

## Failures and retries

No failed measured requests.

- Logical requests with a retry: **0**.
- Warm-ups excluded from all tables: **27**.

## Notes

- The measured workload is 3 models × 5 questions × 3 contexts × 3 chunk settings = 135 logical requests. Warm-up and validation calls are not part of the 135.
- One warm-up request per model/context/chunk combination uses the project's existing `preload_model` path at the selected context size. It is recorded in `warmups.csv` and excluded from all metric tables.
- Output limit policy: `fixed 512 primary output tokens for every model and every context so the benchmark is comparable; the existing Qwen emergency fallback is allowed but flagged when it exceeds the primary limit`. The app's own UI still uses its context-dependent project budget; this benchmark opts for a fixed primary limit to compare contexts and models.
- Temperature and seed are the project settings: 0.1 / 42.
- The benchmark index is a new SQLite+numpy index inside the run directory. The production app index and chat database were not deleted, recreated or modified.
- PDF source used: `/work/PDFs`. OWL source used: `/work/company_server.owl`.
- The user may rerun the script after manually changing the iGPU allocation (e.g. 4, 6 or 8 GB). The script records the value it detects, if any, and never changes it.
- A failed request is recorded with `success=false`; the script retries once and records both errors. Results are not declared valid if any request failed.

## Charts

- `charts/01_generation_speed_by_model_context_chunks.png`
- `charts/02_generation_time_by_model_context_chunks.png`
- `charts/03_total_application_time_by_model_context_chunks.png`
- `charts/04_prompt_processing_time_by_model_context_chunks.png`
- `charts/05_retrieval_time_by_chunks.png`
- `charts/06_input_tokens_by_context_chunks.png`
