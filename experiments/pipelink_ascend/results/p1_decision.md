# P1 decision

- stage: P1
- run_id: `ascend-interaction-p1-20261203T030153Z-xfPWQO`
- commit: `2c3c09163a75b2651ab6e2cb7ddc1df4b96d9e3c` (`add p0 results`). The collector under `experiments/pipelink_ascend/interaction/` is untracked. `manifest.json` `source_hashes` match those files on disk.
- config hashes (sha256): `configs/l1_gemm_relu.json` `f91848ba0b7fb02cef80cda3467eeb35ab2359bc3518da857fe9128ae464fd91`; `configs/l1_rmsnorm.json` `15c366acbabc8332be756d83758b80e192709bda9c0edd9cd0aab867abe08016`
- manifest_hash: `171a303cd37a2de63a12ee00d6c092356df411664339b68a917ac248b4904cd6`
- plan_seed: 1701. Order seeds: smoke 1700, discovery 1702, replication 1703.
- software: Python 3.12.13, torch 2.10.0+cpu, torch_npu 2.10.0.post4, triton 3.2.0, triton_ascend 3.2.2, driver 25.5.2, chip `Ascend910_9382`. Same torch/triton batch as the official P0 run. Visible device count was 1 via `ASCEND_RT_VISIBLE_DEVICES=0`.
- planned: 21 quartets, 84 cells, 2 sessions, 12 blocks. Smoke shapes `(128,128,128)` and `(4,1024)` are outside the 21.
- completed four-cell quartets in both sessions: 21/21
- failed or incomplete rows: 0. Every planned cell is `ok` in discovery and in replication (168/168). No compile, numeric, runtime, or timeout failure. No `not_executed` rows.
- card_seconds: 77.4 (smoke 20.7, discovery 51.6, replication 5.0). Tokens: 0.
- budget: cap 1741.7 card-seconds and 10800 s wall, from the smoke formula in `budget.json`. Discovery plus replication used 56.7 card-seconds. The cap was not reached.
- stable_reversal/planned: 0/21
- stable_reversal/complete: 0/21
- stable strata: []
- other classes: same_direction 15/21, weak_or_unstable 6/21, infeasible 0, indeterminate 0
- decision: **stop**
- replication session used: `replication`. No `replication_rerun`.
- threshold: discovery A/A only, written before any A/B effect. G δ = noise_scale = 0.0804677432476622 (n=216). R δ = noise_scale = 0.18506927280820212 (n=288). Both exceed `log(1.03)`.
- replication A/A: G p95 0.058618 (n=216), R p95 0.258777 (n=288). Drift would require a family p95 above twice the discovery noise scale (G 0.1609, R 0.3701). Neither crossed it.
- drift: none
- raw: `ascend-interaction-p1-20261203T030153Z-xfPWQO/p1/` — `attempts.jsonl`, `blocks.jsonl`, `block_store/`, `costs.jsonl`, `threshold.json`, `replication_noise.json`, `quartets.csv`, `reversals.png`, `manifest.json`, `schedule.jsonl`

Positive d0 or d1 means the edit was faster in that context. A stable reversal requires both sessions to clear delta in opposite directions and to agree which context favors the edit.

| quartet | family | M band | discovery d0 | discovery d1 | replication d0 | replication d1 | class |
|---|---|---|---:|---:|---:|---:|---|
| g_gemm_01 | G | le32 | -0.1786 | -0.1804 | -0.1912 | -0.1914 | same_direction |
| g_gemm_02 | G | 33_256 | 0.0268 | -0.0065 | 0.0041 | 0.0110 | weak_or_unstable |
| g_gemm_03 | G | 33_256 | 0.1505 | 0.1545 | 0.1299 | 0.1901 | same_direction |
| g_gemm_04 | G | gt256 | 0.7259 | 0.6333 | 0.5959 | 0.6243 | same_direction |
| g_gemm_05 | G | gt256 | 0.1030 | 0.0709 | 0.1093 | 0.0914 | weak_or_unstable |
| g_gemm_06 | G | 33_256 | 0.2210 | 0.2530 | 0.1889 | 0.1324 | same_direction |
| g_hold_01 | G | le32 | -0.2292 | -0.2326 | -0.2030 | -0.2184 | same_direction |
| g_hold_02 | G | gt256 | 0.2286 | 0.2771 | 0.2433 | 0.2410 | same_direction |
| g_hold_03 | G | 33_256 | 0.0817 | 0.1003 | 0.1447 | 0.0934 | same_direction |
| r_main_1x1024 | R | le32 | -0.0842 | -0.1280 | -0.2854 | -0.1971 | weak_or_unstable |
| r_main_1x4096 | R | le32 | -0.0083 | 0.2531 | -0.0266 | 0.1686 | weak_or_unstable |
| r_main_1x8192 | R | le32 | 0.2740 | 0.4213 | 0.2234 | 0.3703 | same_direction |
| r_main_32x1024 | R | le32 | -0.4799 | -0.6244 | -0.4039 | -0.5756 | same_direction |
| r_main_32x4096 | R | le32 | -0.6648 | -0.5320 | -0.6409 | -0.6927 | same_direction |
| r_main_32x8192 | R | le32 | -0.5147 | -0.3956 | -0.5852 | -0.4442 | same_direction |
| r_main_512x1024 | R | gt256 | -0.3725 | -0.3752 | -0.5115 | -0.4123 | same_direction |
| r_main_512x4096 | R | gt256 | -0.5468 | -0.3623 | -0.4844 | -0.3133 | same_direction |
| r_main_512x8192 | R | gt256 | -0.2813 | -0.1411 | -0.2847 | -0.1496 | weak_or_unstable |
| r_holdout_7x1536 | R | le32 | -0.2730 | -0.3637 | -0.3161 | -0.3980 | same_direction |
| r_holdout_127x3072 | R | 33_256 | -0.5812 | -0.5599 | -0.7009 | -0.5229 | same_direction |
| r_holdout_513x4097 | R | gt256 | -0.2827 | -0.1941 | -0.2658 | -0.1700 | weak_or_unstable |

## Acceptance

- planned cells: 84
- rows in the rebuilt table: 21
- timings in `blocks.jsonl` are written only for finite positive device samples
- no training output and no test-label fields are part of this run

Next: stop the reversal main line. Do not start P2. The grouped manifest and the selection model are not implemented, and this matrix does not meet the reversal gate (at least 3 stable reversals in at least 2 predefined `(family, M-band)` strata).

## Isolation

Logical device 0 is NPU 1 chip 0, phy-id 2, bus `0000:99:00.0`. The sibling die is phy-id 3, bus `0000:9B:00.0`. Each session refused to start unless both dies were at AICore 0 and no foreign process was on NPU 1. `artifacts/env_smoke.json`, `env_discovery.json`, `env_replication.json`, and the three `npu_after_*.txt` snapshots show both dies at AICore 0. Package power stayed near 173–189 W and 47–49°C. The only NPU 1 process in those snapshots is the measurement `python`. Sibling HBM stayed at the idle baseline, 2882 MB.

## What was checked

Each cell was compiled, checked against the CPU FP32 reference, then timed. The timed input is the frozen random seed 11 tensor. Correctness also used seeds 29 and 47, plus G `zeros` / `relu_cutoff` / `bias_only` and R `zeros` / `large` / `small`. Gates are G `(0.25, 0.05)` and R `(0.004, 0.002)`. The 176 cell logs contain 1056 cases, all passed, all finite. Largest absolute error is 0.125 on G (`g_gemm_02`, random seed 11) and 0.00390625 on R (`r_main_512x4096`, random seed 29). A fused GEMM with the bias zeroed was rejected (`max_abs` 2.1875). An RMSNorm that dropped the rsqrt was rejected (`max_abs` 3.015625).

Timing is one NPU graph of 20 full operator calls, warmed up at least 3 times, pre-replayed once, then replayed with NPU events. Microseconds per call are `elapsed_ms * 1000 / 20`. Each block replays the four A/B cells and four A/A graphs. `block_store` has 252 discovery, 252 replication, and 24 smoke block files. Every complete block contains each A/B label once, positions are `0..n-1`, and every `device_us` is finite and positive. `blocks.jsonl` has 4224 sample rows. Recomputed block medians match `quartets.csv` to its 6 decimal places, and the 21 labels match the rule in section 5.

## Continuous interaction

`d0` and `d1` positive means the edit was faster in that context. On this matrix the two contexts agree whenever the effect clears δ.

- G, M≤32 (`g_gemm_01`, `g_hold_01`): the fused epilogue is slower than the two-launch split in both tiles, in both sessions.
- G, the shapes that clear δ at larger M (`g_gemm_03`, `g_gemm_04`, `g_gemm_06`, `g_hold_02`, `g_hold_03`): the fused epilogue is faster in both tiles. The largest is `g_gemm_04`, with session-median log ratios 0.60–0.73.
- R, the shapes that clear δ: the two-kernel partial-sum edit is slower than the single row kernel, except `r_main_1x8192`, where it is faster in both block sizes.
- `g_gemm_02`, `g_gemm_05`, `r_main_1x1024`, `r_main_1x4096`, `r_main_512x8192`, and `r_holdout_513x4097` do not clear δ in both contexts in both sessions.

`I = median_block(d1-d0)` is in `quartets.csv`. Its sign agrees across the two sessions for 12/21 quartets. No quartet has `|I| > 2δ` in both sessions (G `2δ` = 0.1609, R `2δ` = 0.3701). The edit effect is often larger than the A/A noise; the difference between the two predefined contexts is not. `reversals.png` shows the 12 raw blocks per session and the session medians. Medians sit in the same-sign quadrants. R raw blocks scatter across the noise band, which is why R's discovery δ is 0.185.
