import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_sort_kernel(X, Y, OUT, size, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < size
    base = row * size
    xv = tl.load(X + base + offs, mask=mask_off, other=0.0)
    yv = tl.load(Y + base + offs, mask=mask_off, other=0.0)
    m = (xv > 0) & (yv > 0)
    cnt = tl.sum(m.to(tl.int32), 0)
    val = (offs >= (size - cnt)).to(tl.float32)
    tl.store(OUT + base + offs, val, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        size = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(size)
        _logical_and_sort_kernel[(batch_size,)](x, y, out, size, BLOCK_SIZE=BLOCK_SIZE)
        return out
