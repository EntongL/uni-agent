import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(x_ptr, counts_ptr, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m, other=float('nan'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    tl.store(counts_ptr + pid, tl.sum(sel, axis=0))


@triton.jit
def _gather_kernel(x_ptr, out_ptr, counts_ptr, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m, other=float('nan'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    bsum = tl.cumsum(sel, axis=0)
    base = 0
    for p in range(0, pid):
        base = base + tl.load(counts_ptr + p)
    rank = base + bsum - 1
    tl.store(out_ptr + rank, x, mask=(sel == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        xdev = x.device
        BLOCK = 1024
        num_blocks = triton.cdiv(N, BLOCK)
        counts = torch.empty((num_blocks,), dtype=torch.int32, device=xdev)
        _count_kernel[(num_blocks,)](x, counts, N, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        out = torch.empty((N,), dtype=x.dtype, device=xdev)
        _gather_kernel[(num_blocks,)](x, out, counts, N, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        total = counts.sum()
        return out[:total]
