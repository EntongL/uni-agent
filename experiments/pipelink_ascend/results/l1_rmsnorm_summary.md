# L1 residual RMSNorm

Source composition compiled as one Triton kernel. This does not establish a PipeLink object linker on the NPU.

B0 is PyTorch eager on the NPU with FP32 accumulation. B1 is four Triton launches with FP32 global intermediates. B2 is one inline fused kernel. B3 is the contract-composed kernel.

Device time is the median of 5 NPU-graph replays. Each replay contains 20 calls. Host time is a separate eager loop and still includes enqueue gaps.

| shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1x1024 | main | 13.73 | 4.24 | 2.22 | 2.50 | 1.694 | 0.1291 | pass | batch ranges overlap |
| 1x4096 | main | 15.35 | 6.07 | 4.11 | 4.06 | 1.493 | -0.0110 | pass | batch ranges overlap |
| 1x8192 | main | 18.98 | 8.53 | 6.15 | 6.13 | 1.392 | -0.0044 | pass | batch ranges overlap |
| 32x1024 | main | 47.23 | 11.07 | 4.58 | 4.35 | 2.548 | -0.0519 | pass | batch ranges separate |
| 32x4096 | main | 61.93 | 13.98 | 5.84 | 5.79 | 2.412 | -0.0087 | pass | batch ranges overlap |
| 32x8192 | main | 62.91 | 16.28 | 7.94 | 7.96 | 2.046 | 0.0020 | pass | batch ranges separate |
| 512x1024 | main | 83.49 | 49.47 | 22.71 | 22.76 | 2.174 | 0.0021 | pass | batch ranges overlap |
| 512x4096 | main | 103.31 | 69.57 | 28.99 | 28.86 | 2.410 | -0.0043 | pass | batch ranges overlap |
| 512x8192 | main | 134.34 | 88.85 | 53.10 | 52.73 | 1.685 | -0.0069 | pass | batch ranges overlap |
| 7x1536 | holdout | 28.34 | 7.27 | 3.80 | 3.75 | 1.940 | -0.0139 | pass | batch ranges overlap |
| 127x3072 | holdout | 86.92 | 28.06 | 10.79 | 10.76 | 2.608 | -0.0027 | pass | batch ranges overlap |
| 513x4097 | holdout | 107.62 | 78.47 | 45.20 | 45.39 | 1.729 | 0.0042 | pass | batch ranges overlap |

## Stage replacement

- weight_cast_store: `weight_cast_store` -> `weight_cast_store_assoc`, other stage hashes unchanged=True, correct=True
- square_partial: `square_partial` -> `square_partial_sq`, other stage hashes unchanged=True, correct=True

## Contract negatives

- accept_default: pass
- skip_reduction: pass
- fp32_store: pass
- grid_barrier: pass
- column_layout: pass
- alias_output: pass
- wrong_tile: pass
