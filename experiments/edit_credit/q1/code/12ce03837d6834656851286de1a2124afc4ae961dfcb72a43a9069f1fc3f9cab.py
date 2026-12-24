import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    # Product reduction over a 1-D tensor using log-sum-exp:
    # prod(x) = exp(sum(log(x)))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    s = tl.sum(tl.log(x))
    tl.store(Out + pid, tl.exp(s))


@triton.jit
def _argmax_0d_kernel(Val, Out):
    # First-occurrence argmax over a single (0-d) element: the maximum is the
    # only element, so the first index at which the running max is achieved is 0.
    v = tl.load(Val)
    best = v
    idx = 0
    idx = tl.where(v > best, 0, idx)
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
