# L1 residual RMSNorm

Source composition compiled as one Triton kernel. This does not establish a PipeLink object linker on the NPU.

B0 is PyTorch eager on the NPU with FP32 accumulation. B1 is four Triton launches with FP32 global intermediates. B2 is one inline fused kernel. B3 is the contract-composed kernel.

Device time is the median of 5 event-timed batches. A batch is 50 launches. The event window includes stream gaps when launch latency is visible.

| shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1x1024 | main | 193.64 | 220.22 | 57.96 | 58.23 | 3.782 | 0.0046 | fail | batch ranges overlap |
| 1x4096 | main | 179.41 | 218.25 | 57.64 | 58.24 | 3.747 | 0.0105 | fail | batch ranges overlap |
| 1x8192 | main | 179.31 | 219.92 | 57.75 | 58.35 | 3.769 | 0.0105 | pass | batch ranges overlap |
| 32x1024 | main | 181.95 | 220.77 | 58.70 | 58.19 | 3.794 | -0.0087 | fail | batch ranges overlap |
| 32x4096 | main | 181.38 | 215.52 | 57.89 | 58.38 | 3.692 | 0.0085 | fail | batch ranges overlap |
| 32x8192 | main | 164.36 | 221.97 | 58.77 | 58.55 | 3.791 | -0.0038 | fail | batch ranges overlap |
| 512x1024 | main | 162.89 | 220.92 | 58.27 | 58.28 | 3.791 | 0.0001 | fail | batch ranges overlap |
| 512x4096 | main | 166.65 | 221.59 | 57.97 | 58.36 | 3.797 | 0.0067 | fail | batch ranges overlap |
| 512x8192 | main | 165.25 | 220.00 | 58.18 | 58.83 | 3.740 | 0.0112 | fail | batch ranges overlap |
| 7x1536 | holdout | 182.22 | 221.36 | 58.72 | 58.31 | 3.796 | -0.0069 | fail | batch ranges overlap |
| 127x3072 | holdout | 164.62 | 220.98 | 57.86 | 58.75 | 3.762 | 0.0152 | fail | batch ranges overlap |
| 513x4097 | holdout | 165.34 | 219.90 | 58.66 | 59.13 | 3.719 | 0.0081 | fail | batch ranges overlap |

## Stage replacement

- weight_cast_store: `weight_cast_store` -> `weight_cast_store_assoc`, other stage hashes unchanged=True, correct=False
- square_partial: `square_partial` -> `square_partial_sq`, other stage hashes unchanged=True, correct=False

## Contract negatives

- accept_default: pass
- skip_reduction: pass
- fp32_store: pass
- grid_barrier: pass
- column_layout: pass
- alias_output: pass
- wrong_tile: pass
