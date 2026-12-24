import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     n_rows, n_cols,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    mask = tl.arange(0, BLOCK_SIZE) < n_cols
    x = tl.load(base + mask, other=0.0, mask=mask)
    # torch.any over the row: true if any element is nonzero.
    # Use max over 0/1 flags (exact for 0/1 values) instead of a wide sum.
    any_val = tl.max((x != 0.0).to(tl.int32), axis=0)
    b = tl.load(bias_ptr)
    y = (any_val.to(tl.float32) + b).to(tl.float64)
    # nn.GELU() default 'none' form: 0.5 * y * (1 + erf(y / sqrt(2))).
    # Abramowitz & Stegun 7.1.26 erf approximation, |err| < 1.5e-7,
    # evaluated in fp64 to avoid the NPU's tl.erf polynomial error.
    z = y * 0.70710678118654752440
    t = 1.0 / (1.0 + 0.3275911 * z)
    p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
          - 0.284496736) * t + 0.254829592) * t
    erf_z = (1.0 - p * tl.exp(-z * z)).to(tl.float32)
    out = (0.5 * y * (1.0 + erf_z)).to(tl.float32)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((n_rows, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_cols))
        _any_gelu_kernel[(n_rows,)](
            x, self.bias, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
