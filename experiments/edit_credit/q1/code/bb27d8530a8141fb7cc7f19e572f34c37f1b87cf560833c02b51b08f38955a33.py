import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    xptr = X + offs
    x = tl.load(xptr)
    x = tl.maximum(x, 0.0)
    res = tl.where(x > 0.5, x, x * 2.0)
    tl.store(Y + offs, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        # number of programs needed to cover numel elements
        nprog = triton.cdiv(numel, BLOCK_SIZE)
        # keep grid <= 65535; if larger, fall back to looping tiles
        if nprog <= 65535:
            grid = (nprog,)
            _relu_where_kernel[grid](x, y, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _relu_where_kernel_loop[(1024,)](x, y, numel, BLOCK_SIZE=BLOCK_SIZE)
        return y


@triton.jit
def _relu_where_kernel_loop(X, Y, numel, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = start_pid * BLOCK_SIZE
    offs_in = tl.arange(0, BLOCK_SIZE)
    for block in range(start_pid, numel, BLOCK_SIZE * num_progs):
        offs = block * BLOCK_SIZE + offs_in
        mask = offs < numel
        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x, 0.0)
        res = tl.where(x > 0.5, x, x * 2.0)
        tl.store(Y + offs, res, mask=mask)
