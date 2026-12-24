import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     N,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    acc = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N
        v = tl.load(base + offs, mask=m, other=0.0)
        acc += tl.sum(tl.where(v != 0.0, 1.0, 0.0), axis=0)

    any_val = tl.where(acc > 0.0, 1.0, 0.0)
    b = tl.load(bias_ptr)
    z = any_val + b
    # GELU(erf) = 0.5*z*(1+erf(z/sqrt(2))) = 0.5*z + 0.5*z*erf(z/sqrt(2)).
    # Splitting avoids float32 cancellation in (1+erf) for the z>0 branch.
    e = tl.math.erf(z * 0.7071067811865476)
    out = 0.5 * z + 0.5 * z * e
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK=1024)
        return out
