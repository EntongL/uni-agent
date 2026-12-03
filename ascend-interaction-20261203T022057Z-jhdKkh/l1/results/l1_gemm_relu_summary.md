# L1 GEMM + bias + ReLU

One frozen GEMM tile, source-composed epilogue, whole-kernel compile. This is not an object-link result.

B0 is PyTorch eager FP32 matmul, bias and ReLU. B1 stores the FP32 accumulator, then runs bias, ReLU and cast as three row-wise launches. A standalone 128x128 FP32 ReLU overflowed UB, so those launches use 1024-wide chunks. B2 is the fused kernel. B3 calls the stage functions inside one kernel.

| case | shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| gemm_01 | 32x1024x1024 | main | 24.65 | 17.97 | 17.29 | 17.37 | 1.034 | 0.0045 | pass | batch ranges overlap |
| gemm_02 | 128x1024x4096 | main | 52.47 | 39.84 | 34.10 | 34.20 | 1.165 | 0.0027 | pass | batch ranges overlap |
| gemm_03 | 256x4096x1024 | main | 86.76 | 62.20 | 42.79 | 43.11 | 1.443 | 0.0075 | pass | batch ranges overlap |
| gemm_04 | 1024x1024x1024 | main | 71.90 | 78.81 | 32.85 | 33.05 | 2.385 | 0.0058 | pass | batch ranges overlap |
| gemm_05 | 1024x4096x4096 | main | 526.98 | 385.50 | 311.79 | 310.59 | 1.241 | -0.0038 | pass | batch ranges overlap |
| gemm_06 | 65x1000x257 | main | 31.91 | 24.16 | 14.16 | 14.22 | 1.699 | 0.0045 | pass | batch ranges overlap |
| hold_01 | 17x768x1024 | holdout | 21.03 | 17.08 | 17.49 | 17.39 | 0.982 | -0.0052 | pass | batch ranges overlap |
| hold_02 | 384x2048x1536 | holdout | 77.17 | 59.00 | 37.30 | 37.40 | 1.578 | 0.0025 | pass | batch ranges overlap |
| hold_03 | 129x1025x513 | holdout | 44.65 | 30.27 | 21.03 | 21.03 | 1.440 | 0.0001 | pass | batch ranges overlap |

## Same-semantic stage swap

- activation: `relu` -> `relu_where`, other hashes unchanged=True, correct=True
- bias: `bias` -> `bias_commuted`, other hashes unchanged=True, correct=True

## SiLU epilogue smoke

Same GEMM and bias stages, activation replaced by SiLU, correct=True on 2 shapes.

## Contract negatives

- accept_default: pass
- skip_gemm: pass
- fp32_store: pass
- grid_barrier: pass
- column_layout: pass
- alias_output: pass
- wrong_tile: pass
