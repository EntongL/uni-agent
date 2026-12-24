import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(x_ptr + row * in_features + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(vals)) > 0
    result = tl.where(any_val, 1.0, 0.0)
    b = tl.load(bias_ptr)
    # GELU exact (erf form) in double precision to match torch closely
    y0 = b.to(tl.float64)
    y1 = (1.0 + b).to(tl.float64)
    out0 = 0.5 * y0 * (1.0 + tl.math.erf(y0 * 0.70710678118654752440))
    out1 = 0.5 * y1 * (1.0 + tl.math.erf(y1 * 0.70710678118654752440))
    out = tl.where(any_val, out1, out0)
    tl.store(out_ptr + row, out.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(self.in_features)
        _any_gelu_kernel[(x.shape[0],)](
            x, self.bias, out, self.in_features, BLOCK=BLOCK
        )
        return out
