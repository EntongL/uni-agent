import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    prod = tl.prod(x)
    tl.store(Out + pid, prod)


@triton.jit
def _argmax_0d_kernel(Val, Out):
    # argmax over a single (0-d) element: the maximum is the only element,
    # so the first-occurrence index is always 0.
    v = tl.load(Val)
    idx = tl.where(v >= v, 0, 0)
    tl.store(Out, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = 1024
        partials = torch.empty(triton.cdiv(n, BLOCK_SIZE), dtype=x.dtype, device=x.device)
        _prod_kernel[(triton.cdiv(n, BLOCK_SIZE),)](x, partials, n, BLOCK_SIZE=BLOCK_SIZE)
        prod_val = torch.empty((), dtype=x.dtype, device=x.device)
        _prod_kernel[(1,)](partials, prod_val, partials.numel(), BLOCK_SIZE=1024)
        out = torch.empty((), dtype=torch.int64, device=x.device)
        _argmax_0d_kernel[(1,)](prod_val, out)
        return out
