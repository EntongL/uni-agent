import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    N,  # in_features (reduction dim)
    BLOCK_N: tl.constexpr,
):
    # One program per row.
    row = tl.program_id(0)
    base = x_ptr + row * N

    # torch.any(x, dim=1): a row is "any" if any element is nonzero.
    any_val = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        any_val = tl.maximum(any_val, tl.max(tl.abs(vals), axis=0))
    any_f = tl.where(any_val > 0, 1.0, 0.0)

    # gelu(any + bias) with the exact erf form used by torch.nn.GELU()
    # (approximate='none'):  0.5 * v * (1 + erf(v / sqrt(2)))
    # tl.math.erf is the libm erf routine, matching torch's CPU reference.
    b = tl.load(bias_ptr)
    v = any_f + b
    gelu = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    tl.store(out_ptr + row, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_N=1024)
        return out
