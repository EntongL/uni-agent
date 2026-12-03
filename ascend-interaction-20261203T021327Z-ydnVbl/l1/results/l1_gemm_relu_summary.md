# L1 GEMM + bias + ReLU

One frozen GEMM tile, source-composed epilogue, whole-kernel compile. This is not an object-link result.

B0 is PyTorch eager FP32 matmul, bias and ReLU. B1 stores the FP32 accumulator, then runs bias, ReLU and cast as three row-wise launches. A standalone 128x128 FP32 ReLU overflowed UB, so those launches use 1024-wide chunks. B2 is the fused kernel. B3 calls the stage functions inside one kernel.

| case | shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| gemm_01 | 32x1024x1024 | main | 26.35 | 18.51 | 17.38 | 17.40 | 1.064 | 0.0012 | pass | batch ranges overlap |
| gemm_02 | 128x1024x4096 | main | 54.64 | 39.57 | 33.26 | 33.11 | 1.195 | -0.0044 | pass | batch ranges overlap |
| gemm_03 | 256x4096x1024 | main | 90.20 | 63.18 | 43.46 | 43.48 | 1.453 | 0.0005 | pass | batch ranges overlap |
| gemm_04 | 1024x1024x1024 | main | 78.12 | 78.33 | 33.67 | 33.51 | 2.338 | -0.0048 | pass | batch ranges overlap |
| gemm_05 | 1024x4096x4096 | main | 535.30 | 384.73 | 309.12 | 308.91 | 1.245 | -0.0007 | pass | batch ranges overlap |
| gemm_06 | 65x1000x257 | main | 33.65 | 23.51 | 13.79 | 13.66 | 1.720 | -0.0089 | pass | batch ranges overlap |
| hold_01 | 17x768x1024 | holdout | 22.49 | 17.77 | 17.55 | 17.48 | 1.016 | -0.0042 | pass | batch ranges overlap |
| hold_02 | 384x2048x1536 | holdout | 82.14 | 60.40 | 38.16 | 38.10 | 1.585 | -0.0015 | pass | batch ranges overlap |
| hold_03 | 129x1025x513 | holdout | 46.05 | 31.18 | 21.75 | 21.60 | 1.444 | -0.0069 | pass | batch ranges overlap |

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
