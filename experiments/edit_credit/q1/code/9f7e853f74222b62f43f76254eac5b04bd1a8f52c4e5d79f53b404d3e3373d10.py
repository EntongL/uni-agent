import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduce_kernel(
    x_ptr,
    out_ptr,
    N,  # in_features (reduction dim)
    BLOCK_N: tl.constexpr,
):
    # One program per row: compute torch.any(x, dim=1) via tl.load / tl.store.
    row = tl.program_id(0)
    base = x_ptr + row * N

    any_val = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        m = tl.max(tl.abs(vals), axis=0)
        any_val = tl.maximum(any_val, m)
    out = tl.where(any_val > 0, 1.0, 0.0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        any_out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _any_reduce_kernel[(B,)](x, any_out, N, BLOCK_N=1024)
        return self.gelu(any_out + self.bias)
