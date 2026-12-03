# P0 decision

- stage: P0
- run_id: `ascend-interaction-20261203T022057Z-jhdKkh`
- commit: `d5fb84289e4f95e3a7f768ff440326e89c1e0a06`
- tracked worktree at launch: clean. `pilot-source.patch` is empty.
- config hashes (sha256): `configs/l1_gemm_relu.json` `f91848ba0b7fb02cef80cda3467eeb35ab2359bc3518da857fe9128ae464fd91`; `configs/l1_rmsnorm.json` `15c366acbabc8332be756d83758b80e192709bda9c0edd9cd0aab867abe08016`
- software: Python 3.12.13, torch 2.10.0+cpu, torch_npu 2.10.0.post4, triton 3.2.0, triton_ascend 3.2.2, CANN 9.1.0 (`timestamp=20260730_231653901`), driver 25.5.2. Chip `Ascend910_9382`. These match `results/env_gemm.json` and `results/env.json`, so this stays in the existing batch.
- planned: isolate one card and rerun the existing GEMM and RMSNorm mains. GEMM 9 shapes × 4 groups = 36 timed cells. RMSNorm 12 shapes × 4 groups = 48 timed cells. Plus the scripts' contract checks, stage swaps, and SiLU smoke.
- completed: 36/36 GEMM and 48/48 RMSNorm. Every cell passed correctness, has a positive finite device latency, and has 5 raw NPU-graph replay samples. B0 graph capture succeeded (`b0_graph` is null). Contract checks 7/7 on each family. GEMM stage swaps 2/2 and SiLU 2/2 passed. RMSNorm stage swaps 2/2 passed.
- failed: 0
- card time: official quiet run 64 s on one chip (GEMM 28 s, RMSNorm 36 s, 2026-12-03T02:21:06Z–02:22:10Z). An earlier sibling-loaded diagnostic on the same chip used 181 s and is not the official timing. Tokens: 0.
- decision: **proceed**. This machine can produce a trustworthy NPU measurement when the eval package is idle. This is the P0 measurement gate. It is not the section 5 `go` / `stop` / `inconclusive` call, which waits on the P1 reversal matrix.
- raw artifacts: this directory. Summaries: `l1/results/l1_gemm_relu_summary.md`, `l1/results/l1_rmsnorm_summary.md`. JSON: `l1/results/l1_gemm_relu.json`, `l1/results/l1_rmsnorm.json`, `l1/results/env_gemm.json`, `l1/results/env.json`. Logs: `p0-driver.log`, `p0-gemm.log`, `p0-rms.log`, `npu-before.txt`, `npu-after.txt`.
- diagnostic, not official: `../ascend-interaction-20261203T021327Z-ydnVbl`. Same commit and sources, but the sibling die of NPU 1 was running the keepalive matmul.
- next command: P1's `experiments/pipelink_ascend/interaction/pilot.py` is not implemented, so there is no measure command yet. Implement that entry, then run `plan` and `smoke` with the isolation below. Do not start the 21-quartet matrix until those two smokes have a measured card-second cost.

## Isolation

The scheduler exposed 8 chips and did not set `ASCEND_RT_VISIBLE_DEVICES`. `torch.npu.device_count()` was 8, so the P0 script's single-card assert would have failed. A keepalive (`npu_keepalive.py`, pid 201843) was also running a continuous matmul on every chip at about 99% AICore.

Logical device 0 is NPU 1 chip 0, phy-id 2, bus `0000:99:00.0`. Its sibling is logical device 1, NPU 1 chip 1, phy-id 3. The official run set `ASCEND_RT_VISIBLE_DEVICES=0` and stopped the keepalive first. `npu-before.txt` shows every visible chip at AICore 0%, NPU 1 at 175.6 W and 52–53°C, and no NPU process. Python was `/SharePath/lientong/venv/bin/python` because the system `python3` does not have torch.

The diagnostic run left the sibling die at about 98% AICore and 84°C. That was enough to change results: RMSNorm `32×1024` and `32×8192` are historically "batch ranges separate", the sibling run reported both as overlap, and the quiet rerun restored separate. `7×1536` B2 moved from 3.80 µs historically to 4.38 µs with the sibling busy, then back to 3.80 µs when idle. P1 must keep both dies of NPU 1 idle. Keepalive, if still needed to hold the allocation, can occupy logical devices 2–7 only.

## What was checked

Device time is the median of 5 replays. Each replay is one NPU graph of 20 calls, timed with NPU events and divided by 20. No CPU timer and no historical number was written in as a latency.

Correctness uses the frozen gates, GEMM `(atol, rtol) = (0.25, 0.05)` and RMSNorm `(0.004, 0.002)`, against the CPU FP32 reference. GEMM covered `random/zeros/relu_cutoff/bias_only`. RMSNorm covered `random/zeros/large/small`. Largest GEMM absolute error in the logged cells is 0.125. Largest RMSNorm absolute error on the diagnostic run was 0.00390625, and the quiet run's 48 cells all passed the same gate. Reported `max_rel_error` can exceed `rtol` where the reference is near the floor; the pass bit is the absolute gate `atol + rtol * abs(ref)`.

## Official timings

GEMM, quiet card. `spread` is whether the five B2 samples and five B3 samples overlap.

| case | shape | set | B0 | B1 | B2 | B3 | B1/B3 | B3/B2−1 | correct | spread |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| gemm_01 | 32×1024×1024 | main | 24.65 | 17.97 | 17.29 | 17.37 | 1.034 | 0.0045 | pass | overlap |
| gemm_02 | 128×1024×4096 | main | 52.47 | 39.84 | 34.10 | 34.20 | 1.165 | 0.0027 | pass | overlap |
| gemm_03 | 256×4096×1024 | main | 86.76 | 62.20 | 42.79 | 43.11 | 1.443 | 0.0075 | pass | overlap |
| gemm_04 | 1024×1024×1024 | main | 71.90 | 78.81 | 32.85 | 33.05 | 2.385 | 0.0058 | pass | overlap |
| gemm_05 | 1024×4096×4096 | main | 526.98 | 385.50 | 311.79 | 310.59 | 1.241 | −0.0038 | pass | overlap |
| gemm_06 | 65×1000×257 | main | 31.91 | 24.16 | 14.16 | 14.22 | 1.699 | 0.0045 | pass | overlap |
| hold_01 | 17×768×1024 | holdout | 21.03 | 17.08 | 17.49 | 17.39 | 0.982 | −0.0052 | pass | overlap |
| hold_02 | 384×2048×1536 | holdout | 77.17 | 59.00 | 37.30 | 37.40 | 1.578 | 0.0025 | pass | overlap |
| hold_03 | 129×1025×513 | holdout | 44.65 | 30.27 | 21.03 | 21.03 | 1.440 | 0.0001 | pass | overlap |

RMSNorm, quiet card.

| shape | set | B0 | B1 | B2 | B3 | B1/B3 | B3/B2−1 | correct | spread |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1×1024 | main | 13.90 | 4.23 | 2.61 | 2.40 | 1.761 | −0.0801 | pass | overlap |
| 1×4096 | main | 15.17 | 6.05 | 4.02 | 4.07 | 1.485 | 0.0127 | pass | overlap |
| 1×8192 | main | 19.29 | 8.70 | 6.15 | 6.35 | 1.371 | 0.0314 | pass | overlap |
| 32×1024 | main | 48.12 | 11.08 | 4.59 | 4.35 | 2.549 | −0.0527 | pass | separate |
| 32×4096 | main | 62.23 | 14.61 | 6.38 | 6.09 | 2.399 | −0.0458 | pass | overlap |
| 32×8192 | main | 66.60 | 16.96 | 8.28 | 8.37 | 2.027 | 0.0105 | pass | separate |
| 512×1024 | main | 82.62 | 49.43 | 22.19 | 22.22 | 2.225 | 0.0013 | pass | overlap |
| 512×4096 | main | 98.88 | 65.41 | 29.80 | 29.65 | 2.206 | −0.0052 | pass | overlap |
| 512×8192 | main | 138.06 | 87.70 | 52.73 | 52.50 | 1.670 | −0.0043 | pass | overlap |
| 7×1536 | holdout | 29.30 | 7.24 | 3.80 | 3.76 | 1.924 | −0.0095 | pass | overlap |
| 127×3072 | holdout | 84.38 | 27.29 | 10.44 | 10.67 | 2.558 | 0.0220 | pass | overlap |
| 513×4097 | holdout | 104.32 | 75.10 | 45.59 | 45.39 | 1.655 | −0.0043 | pass | overlap |

Holdout shapes are already-seen data. They were rerun only because the existing scripts include them.

## Difference from historical B2

B2 median, microseconds. "Overlap" means the five quiet samples and the five historical samples share a range.

| case | historical B2 | quiet B2 | quiet/hist − 1 | sample ranges overlap |
|---|---:|---:|---:|---|
| gemm_01 | 18.46 | 17.29 | −6.3% | yes, only because each run has one ~24 µs sample; the other four sit near 18.0–18.9 historically and 17.25–17.33 now |
| gemm_02 | 32.91 | 34.10 | +3.6% | yes |
| gemm_03 | 45.03 | 42.79 | −5.0% | yes, again via one high sample; the remaining samples sit lower than history |
| gemm_04 | 33.46 | 32.85 | −1.8% | no (history 33.33–34.26, quiet 32.64–32.96) |
| gemm_05 | 308.88 | 311.79 | +0.9% | yes |
| gemm_06 | 14.57 | 14.16 | −2.8% | yes |
| hold_01 | 17.72 | 17.49 | −1.3% | yes |
| hold_02 | 37.32 | 37.30 | −0.0% | yes |
| hold_03 | 22.02 | 21.03 | −4.5% | yes |
| 1×1024 | 2.22 | 2.61 | +18% | yes; both runs mix a ~9 µs sample with a ~2 µs cluster, so the median of five is unstable |
| 1×4096 | 4.11 | 4.02 | −2.1% | yes |
| 1×8192 | 6.15 | 6.15 | 0.0% | yes |
| 32×1024 | 4.58 | 4.59 | +0.2% | yes |
| 32×4096 | 5.84 | 6.38 | +9.2% | yes, via one ~13 µs sample in each run |
| 32×8192 | 7.94 | 8.28 | +4.3% | no (history 7.926–7.941, quiet 8.254–8.313) |
| 512×1024 | 22.71 | 22.19 | −2.3% | yes |
| 512×4096 | 28.99 | 29.80 | +2.8% | no (history 28.89–29.06, quiet 29.76–30.26) |
| 512×8192 | 53.10 | 52.73 | −0.7% | yes |
| 7×1536 | 3.80 | 3.80 | −0.1% | yes |
| 127×3072 | 10.79 | 10.44 | −3.3% | yes |
| 513×4097 | 45.20 | 45.59 | +0.9% | yes |

`hold_01` (`17×768×1024`) is the shape the plan flagged. Quiet B2 is 1.3% below history and the replay ranges overlap. B1/B3 is 0.982 against a historical 0.986, still on the same side of 1, with B2 and B3 ranges overlapping. That matches the note that the small historical gap is a clue, not a separated effect.

The two RMSNorm shapes that historically had separate B2/B3 ranges, `32×1024` (`B3/B2−1 = −0.053`) and `32×8192` (`+0.011`), are separate again on the quiet card. They were not separate while the sibling die was busy.

Three B2 comparisons do not overlap history even on an idle package: GEMM `gemm_04` (−1.8%), RMSNorm `32×8192` (+4.3%), RMSNorm `512×4096` (+2.8%). The source and toolchain match, so this is cross-session level shift, not a code change. Within a run the five samples on those shapes are tight. Absolute microseconds from another day are not a baseline. P1 already compares paired cells inside one block and estimates noise from A/A; that is the measurement to use. Short kernels also emit a single replay several microseconds above the cluster (`1×1024` spans about 2–9 µs), so a five-sample median there is a weak summary.

## Cost note for the next stage

The cold diagnostic compiled and measured 84 cells in 181 card-seconds, about 2 seconds per cell including correctness. The quiet rerun was 64 seconds because kernels were already cached. P1's new epilogues will miss that cache. A full P1 matrix is 21 quartets × 2 sessions, with four cells plus A/A graphs and 12 replays instead of 5. Device replay itself is cheap next to compile. A rough extrapolation is on the order of 10–20 minutes of one card, plus the two smokes. That number is not a frozen budget. Section 5 says to freeze the budget from the smoke's measured card-seconds. The two smokes have not been run.

## Blocker

None for P0. The measurement path works on one idle package: correctness, graph capture, and finite positive device samples all came back.

Before P1, keep `ASCEND_RT_VISIBLE_DEVICES=0`, and keep logical devices 0 and 1 free of keepalive. Then add `interaction/pilot.py` and run its `plan` and `smoke` subcommands. Do not treat this file as a reversal decision.
