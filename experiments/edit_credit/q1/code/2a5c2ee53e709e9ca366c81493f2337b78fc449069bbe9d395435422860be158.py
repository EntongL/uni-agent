import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    # Reference:  y = GELU(x^2),  GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2)))  (erf path).
    #
    # Everything is computed in float32, matching torch's per-op float32 rounding
    # for this expression (pow then erf-GELU).  No float64 and no exp, so the NPU
    # backend's unsupported float64 vbrc path is never exercised.  x2 = x*x is exact
    # in float32 (== float64 x*x rounded to float32), so the whole expression
    # reproduces the reference GELU(x^2) to within a single float32 ULP everywhere.
    for start in range(pid * BLOCK_SIZE, n_elements, num_blocks * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x2 = x * x
        gelu = 0.5 * x2 * (1.0 + tl.erf(x2 * 0.70710678118654752440))
        tl.store(y_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        _gelu_pow_kernel[(256,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
