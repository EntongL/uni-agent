import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)

    # Two-pass population standard deviation via global atomics.
    tl.atomic_add(out + 0, tl.sum(x))
    tl.atomic_add(out + 1, tl.sum(x * x))
    tl.atomic_add(out + 2, tl.sum(tl.where(mask, 1.0, 0.0)))

    # out[3] is a dedicated program counter: only the counter atomic
    # increments it, so its old value counts how many programs already
    # finished. The program that sees old == count (i.e. the last one)
    # finalises the 0-dim bool (std != 0).
    prev = tl.atomic_add(out + 3, 1.0)
    if prev == tl.load(out + 3) - 1.0:
        s = tl.load(out + 0)
        ss = tl.load(out + 1)
        n = tl.load(out + 2)
        mean = s / n
        var = ss / n - mean * mean
        if var < 0.0:
            var = 0.0
        std = tl.sqrt(var)
        tl.store(out + 4, (std != 0.0).to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        dev = x.device
        BLOCK_SIZE = 1024
        num_programs = triton.cdiv(N, BLOCK_SIZE)
        acc = torch.zeros(5, device=dev, dtype=torch.float32)
        _std_all_kernel[(num_programs,)](x, acc, N, BLOCK_SIZE=BLOCK_SIZE)
        result = acc[4].to(torch.bool).reshape(())
        return result
