import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_sum_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    diff = x - y
    tl.store(out_ptr + pid, tl.sum(diff * diff))


@triton.jit
def _reduce_kernel(partial_ptr, out_ptr, numel, nprog, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nprog
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    loss = total / numel
    tl.store(out_ptr, tl.log(1.0 + loss))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        BLOCK = 1024
        nprog = (numel + BLOCK - 1) // BLOCK
        partial = torch.empty(nprog, device=x.device, dtype=x.dtype)
        _partial_sum_kernel[(nprog,)](x, y, partial, numel, BLOCK=BLOCK)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        RBLOCK = 1024
        _reduce_kernel[(1,)](partial, out, numel, nprog, BLOCK=RBLOCK)
        return out
