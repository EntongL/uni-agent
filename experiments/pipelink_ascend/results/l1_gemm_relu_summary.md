# L1 GEMM + bias + ReLU

One frozen GEMM tile, source-composed epilogue, whole-kernel compile. This is not an object-link result.

B0 is PyTorch eager FP32 matmul, bias and ReLU. B1 stores the FP32 accumulator, then runs bias, ReLU and cast as three row-wise launches. A standalone 128x128 FP32 ReLU overflowed UB, so those launches use 1024-wide chunks. B2 is the fused kernel. B3 calls the stage functions inside one kernel.

| case | shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| gemm_01 | 32x1024x1024 | main | 24.97 | 19.04 | 18.46 | 18.18 | 1.047 | -0.0150 | pass | batch ranges overlap |
| gemm_02 | 128x1024x4096 | main | 52.05 | 39.20 | 32.91 | 32.85 | 1.193 | -0.0017 | pass | batch ranges overlap |
| gemm_03 | 256x4096x1024 | main | 89.92 | 63.22 | 45.03 | 44.48 | 1.421 | -0.0121 | pass | batch ranges overlap |
| gemm_04 | 1024x1024x1024 | main | 77.08 | 82.44 | 33.46 | 34.21 | 2.410 | 0.0223 | pass | batch ranges overlap |
| gemm_05 | 1024x4096x4096 | main | 519.13 | 389.32 | 308.88 | 308.20 | 1.263 | -0.0022 | pass | batch ranges overlap |
| gemm_06 | 65x1000x257 | main | 32.62 | 22.18 | 14.57 | 13.75 | 1.614 | -0.0566 | pass | batch ranges overlap |
| hold_01 | 17x768x1024 | holdout | 22.12 | 17.55 | 17.72 | 17.79 | 0.986 | 0.0041 | pass | batch ranges overlap |
| hold_02 | 384x2048x1536 | holdout | 80.78 | 59.52 | 37.32 | 37.07 | 1.606 | -0.0067 | pass | batch ranges overlap |
| hold_03 | 129x1025x513 | holdout | 44.39 | 30.55 | 22.02 | 21.91 | 1.395 | -0.0050 | pass | batch ranges overlap |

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
