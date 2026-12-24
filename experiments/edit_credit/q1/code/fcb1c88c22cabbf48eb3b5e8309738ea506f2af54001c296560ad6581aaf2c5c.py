import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_sqrt_kernel(X, Out, TOTAL_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total_tiles = (TOTAL_ELEMENTS + BLOCK_SIZE - 1) // BLOCK_SIZE
    for i in range(pid, total_tiles, npg):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL_ELEMENTS
        x = tl.load(X + offs, mask=mask)
        y = tl.log2(x) * 0.5
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 128
        _log2_sqrt_kernel[(256,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
