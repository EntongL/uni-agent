import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Partial, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for off in range(pid * BLOCK, N, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ax = tl.abs(x)
        # smooth_l1 (beta=1): 0.5*x^2 if |x|<1 else |x|-0.5
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        acc += loss
    tl.store(Partial + pid * BLOCK + tl.arange(0, BLOCK), acc)


@triton.jit
def _reduce_kernel(Partial, Out, N, P, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=Partial.dtype.element_ty)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        acc += tl.load(Partial + idx, mask=mask)
    total = tl.sum(acc)
    tl.store(Out, total / P)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 256
        grid0 = min(256, triton.cdiv(n, BLOCK))
        partial = torch.empty((grid0 * BLOCK,), device=x.device, dtype=x.dtype)
        _smooth_l1_kernel[(grid0,)](x, partial, n, BLOCK=BLOCK)
        out = torch.empty((1,), device=x.device, dtype=x.dtype)
        _reduce_kernel[(1,)](partial, out, grid0 * BLOCK, n, BLOCK=BLOCK)
        return out[0]
