# L1 residual RMSNorm

Source composition compiled as one Triton kernel. This does not establish a PipeLink object linker on the NPU.

B0 is PyTorch eager on the NPU with FP32 accumulation. B1 is four Triton launches with FP32 global intermediates. B2 is one inline fused kernel. B3 is the contract-composed kernel.

Device time is the median of 5 NPU-graph replays. Each replay contains 20 calls. Host time is a separate eager loop and still includes enqueue gaps.

| shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1x1024 | main | 13.99 | 5.34 | 3.55 | 2.54 | 2.102 | -0.2837 | pass | batch ranges overlap |
| 1x4096 | main | 15.67 | 6.11 | 4.69 | 4.04 | 1.511 | -0.1373 | pass | batch ranges overlap |
| 1x8192 | main | 19.40 | 8.56 | 6.17 | 6.20 | 1.380 | 0.0047 | pass | batch ranges overlap |
| 32x1024 | main | 47.69 | 10.52 | 4.05 | 4.01 | 2.624 | -0.0089 | pass | batch ranges overlap |
| 32x4096 | main | 61.96 | 14.61 | 6.19 | 6.14 | 2.379 | -0.0081 | pass | batch ranges overlap |
| 32x8192 | main | 66.27 | 16.99 | 8.27 | 8.30 | 2.048 | 0.0027 | pass | batch ranges overlap |
| 512x1024 | main | 82.51 | 47.04 | 22.22 | 22.09 | 2.130 | -0.0059 | pass | batch ranges overlap |
| 512x4096 | main | 98.72 | 68.79 | 29.52 | 29.49 | 2.332 | -0.0008 | pass | batch ranges overlap |
| 512x8192 | main | 138.26 | 90.24 | 53.16 | 53.15 | 1.698 | -0.0003 | pass | batch ranges overlap |
| 7x1536 | holdout | 29.36 | 7.25 | 4.38 | 3.73 | 1.945 | -0.1487 | pass | batch ranges overlap |
| 127x3072 | holdout | 84.61 | 30.00 | 10.73 | 10.54 | 2.846 | -0.0173 | pass | batch ranges overlap |
| 513x4097 | holdout | 105.02 | 79.48 | 45.50 | 45.73 | 1.738 | 0.0052 | pass | batch ranges overlap |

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
