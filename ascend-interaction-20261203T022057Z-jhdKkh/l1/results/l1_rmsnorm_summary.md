# L1 residual RMSNorm

Source composition compiled as one Triton kernel. This does not establish a PipeLink object linker on the NPU.

B0 is PyTorch eager on the NPU with FP32 accumulation. B1 is four Triton launches with FP32 global intermediates. B2 is one inline fused kernel. B3 is the contract-composed kernel.

Device time is the median of 5 NPU-graph replays. Each replay contains 20 calls. Host time is a separate eager loop and still includes enqueue gaps.

| shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1x1024 | main | 13.90 | 4.23 | 2.61 | 2.40 | 1.761 | -0.0801 | pass | batch ranges overlap |
| 1x4096 | main | 15.17 | 6.05 | 4.02 | 4.07 | 1.485 | 0.0127 | pass | batch ranges overlap |
| 1x8192 | main | 19.29 | 8.70 | 6.15 | 6.35 | 1.371 | 0.0314 | pass | batch ranges overlap |
| 32x1024 | main | 48.12 | 11.08 | 4.59 | 4.35 | 2.549 | -0.0527 | pass | batch ranges separate |
| 32x4096 | main | 62.23 | 14.61 | 6.38 | 6.09 | 2.399 | -0.0458 | pass | batch ranges overlap |
| 32x8192 | main | 66.60 | 16.96 | 8.28 | 8.37 | 2.027 | 0.0105 | pass | batch ranges separate |
| 512x1024 | main | 82.62 | 49.43 | 22.19 | 22.22 | 2.225 | 0.0013 | pass | batch ranges overlap |
| 512x4096 | main | 98.88 | 65.41 | 29.80 | 29.65 | 2.206 | -0.0052 | pass | batch ranges overlap |
| 512x8192 | main | 138.06 | 87.70 | 52.73 | 52.50 | 1.670 | -0.0043 | pass | batch ranges overlap |
| 7x1536 | holdout | 29.30 | 7.24 | 3.80 | 3.76 | 1.924 | -0.0095 | pass | batch ranges overlap |
| 127x3072 | holdout | 84.38 | 27.29 | 10.44 | 10.67 | 2.558 | 0.0220 | pass | batch ranges overlap |
| 513x4097 | holdout | 104.32 | 75.10 | 45.59 | 45.39 | 1.655 | -0.0043 | pass | batch ranges overlap |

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
