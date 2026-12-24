import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))
    mean = tl.sum(x) / cnt
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / cnt
    std = tl.sqrt(var)
    is_nonzero = (std != 0.0)
    tl.store(out + pid, is_nonzero)


@triton.jit
def _and_kernel(Flag, final_out, NUM_PROGRAMS, BLOCK_SIZE: tl.constexpr):
    acc = tl.full((1,), True, tl.int1)
    for start in range(0, NUM_PROGRAMS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < NUM_PROGRAMS
        v = tl.load(Flag + offs, mask=mask, other=True)
        acc = acc & tl.all(v, axis=0)
    tl.store(final_out, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        dev = x.device
        BLOCK_SIZE = 1024
        num_programs = triton.cdiv(N, BLOCK_SIZE)
        flag = torch.empty(num_programs, device=dev, dtype=torch.bool)
        _std_all_kernel[(num_programs,)](x, flag, N, BLOCK_SIZE=BLOCK_SIZE)
        final_out = torch.empty((), device=dev, dtype=torch.bool)
        _and_kernel[(1,)](flag, final_out, num_programs, BLOCK_SIZE=256)
        return final_out
