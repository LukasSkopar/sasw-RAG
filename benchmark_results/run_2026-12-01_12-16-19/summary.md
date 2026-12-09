# RAG benchmark summary

- Run: `2026-12-01_12-16-19`
- Script version: `1.0.0`
- Started: 2026-12-01T12:16:19Z
- Finished: 2026-12-01T13:30:08Z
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
| qwen3:4b | 45 | 45 | 15.73 / 15.48 / 13.28 / 17.79 | 36.92 / 36.39 / 29.77 / 48.15 | 43.83 / 44.31 / 34.23 / 57.88 | 6.75 / 5.41 / 2.92 / 14.05 |
| gemma3:4b | 45 | 45 | 18.91 / 19.02 / 17.70 / 19.92 | 7.31 / 1.10 / 1.00 / 28.49 | 14.73 / 10.53 / 4.18 / 38.00 | 7.29 / 6.73 / 3.02 / 13.05 |
| llama3.1:8b-instruct-q4_K_M | 45 | 45 | 10.36 / 10.43 / 9.49 / 11.02 | 27.84 / 26.58 / 11.59 / 51.80 | 38.03 / 37.42 / 20.72 / 63.65 | 10.03 / 8.02 / 4.40 / 24.75 |

## By model and context size

| Model | Context | n | Gen tok/s | Gen s | Prompt s | Total app s | Input tok | Output tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 2048 | 15 | 17.44 | 32.112 | 4.359 | 36.605 | 2037.3 | 560.1 |
| qwen3:4b | 4096 | 15 | 15.29 | 38.000 | 8.578 | 46.765 | 3646.4 | 580.1 |
| qwen3:4b | 8192 | 15 | 14.46 | 40.637 | 7.303 | 48.131 | 4106.8 | 585.2 |
| gemma3:4b | 2048 | 15 | 19.42 | 3.533 | 4.497 | 8.146 | 906.1 | 66.9 |
| gemma3:4b | 4096 | 15 | 18.90 | 7.575 | 8.384 | 16.088 | 1558.6 | 139.5 |
| gemma3:4b | 8192 | 15 | 18.42 | 10.836 | 8.988 | 19.961 | 1746.3 | 194.7 |
| llama3.1:8b-instruct-q4_K_M | 2048 | 15 | 10.87 | 23.479 | 7.205 | 30.808 | 921.1 | 254.6 |
| llama3.1:8b-instruct-q4_K_M | 4096 | 15 | 10.17 | 28.738 | 13.087 | 41.994 | 1614.1 | 291.9 |
| llama3.1:8b-instruct-q4_K_M | 8192 | 15 | 10.04 | 31.311 | 9.794 | 41.277 | 1816.5 | 313.3 |

## By model and retrieved-chunk setting

| Model | Chunks | n | Gen tok/s | Gen s | Retrieval s | Total app s | Input tok | Output tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 4 | 15 | 16.46 | 35.091 | 0.050 | 43.743 | 2696.4 | 575.7 |
| qwen3:4b | 6 | 15 | 15.65 | 36.691 | 0.052 | 41.678 | 3276.9 | 569.5 |
| qwen3:4b | 8 | 15 | 15.09 | 38.967 | 0.051 | 46.080 | 3817.2 | 580.3 |
| gemma3:4b | 4 | 15 | 19.12 | 6.235 | 0.053 | 13.592 | 1155.5 | 115.9 |
| gemma3:4b | 6 | 15 | 18.93 | 7.512 | 0.048 | 14.170 | 1408.2 | 136.7 |
| gemma3:4b | 8 | 15 | 18.69 | 8.197 | 0.057 | 16.433 | 1647.3 | 148.5 |
| llama3.1:8b-instruct-q4_K_M | 4 | 15 | 10.60 | 26.810 | 0.051 | 39.616 | 1199.0 | 282.7 |
| llama3.1:8b-instruct-q4_K_M | 6 | 15 | 10.35 | 27.695 | 0.053 | 35.530 | 1457.2 | 285.7 |
| llama3.1:8b-instruct-q4_K_M | 8 | 15 | 10.12 | 29.022 | 0.051 | 38.933 | 1695.5 | 291.5 |

## Token and timing statistics

| Model | Avg input | Median input | Avg output | Median output | Avg retrieval s | Median retrieval s | Avg prompt s | Avg total app s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | 3263.5 | 3168.0 | 575.2 | 555.0 | 0.051 | 0.050 | 6.746 | 43.834 |
| gemma3:4b | 1403.6 | 1334.0 | 133.7 | 21.0 | 0.052 | 0.051 | 7.290 | 14.732 |
| llama3.1:8b-instruct-q4_K_M | 1450.6 | 1398.0 | 286.6 | 275.0 | 0.052 | 0.052 | 10.029 | 38.026 |

## Effect of retrieved-chunk setting (all models)

| Chunks | n | Gen tok/s | Gen s | Retrieval s | Total app s |
| --- | --- | --- | --- | --- | --- |
| 4 | 45 | 15.39 | 22.712 | 0.051 | 32.317 |
| 6 | 45 | 14.98 | 23.966 | 0.051 | 30.459 |
| 8 | 45 | 14.63 | 25.395 | 0.053 | 33.815 |

Generation time by chunk setting: 4: 22.71 → 6: 23.97 → 8: 25.40 (rastie)

## Effect of context-window size (all models)

| Context | n | Gen tok/s | Gen s | Prompt s | Input tok | Total app s |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 45 | 15.91 | 19.708 | 5.354 | 1288.2 | 25.186 |
| 4096 | 45 | 14.79 | 24.771 | 10.016 | 2273.0 | 34.949 |
| 8192 | 45 | 14.31 | 27.595 | 8.695 | 2556.5 | 36.456 |

Generation speed by context: 2048: 15.91 → 4096: 14.79 → 8192: 14.31 (klesá)

## Fastest and slowest configuration

- Fastest average total application time: **gemma3:4b / context 2048 / chunks 6** — 5.502 s.
- Slowest average total application time: **qwen3:4b / context 4096 / chunks 8** — 51.894 s.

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
