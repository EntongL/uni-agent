import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    xr = tl.maximum(x, 0.0)                 # torch.relu(x)
    sel = tl.where(xr > 0.5, xr, xr * 2.0)  # torch.where(xr > 0.5, xr, xr * 2)
    tl.store(Y + offs, sel, mask=m)


# Fixed compile-time block size: 8192 elements / 1024 = 8 programs for the
# (64,128) target; the runtime mask keeps arbitrary shapes exact.
_BLOCK_ELEMS = 1024


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        N = xc.numel()
        grid = (triton.cdiv(N, _BLOCK_ELEMS),)
        _relu_where_kernel[grid](xc, out, N, BLOCK_SIZE=_BLOCK_ELEMS)
        return out
