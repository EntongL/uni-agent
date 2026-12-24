import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _equal_reduce_kernel(X, Y, FLAG, N, BLOCK_SIZE: tl.constexpr):
    # Each program checks its tile; writes 0 to FLAG if any mismatch found.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = tl.where(mask, (x == y).to(tl.int32), 1)
    all_eq = tl.min(eq)
    tl.atomic_min(FLAG, all_eq)


@triton.jit
def _multiply_kernel(Y, FLAG, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(Y + offs, mask=mask)
    flag = tl.load(FLAG)
    res = y * flag
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        flag = torch.ones(1, dtype=torch.int32, device=x.device)
        _equal_reduce_kernel[grid](x, y, flag, N, BLOCK_SIZE=BLOCK_SIZE)
        _multiply_kernel[grid](y, flag, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
