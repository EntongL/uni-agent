import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(x_ptr, mask_ptr, threshold, R,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * R + offs)
    m = (x >= threshold).to(tl.int8)
    tl.store(mask_ptr + row * R + offs, m)


@triton.jit
def _ranks_kernel(x_ptr, ranks_ptr, R,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(x_ptr + row * R + offs)
    avail = tl.full((BLOCK_SIZE,), 1, tl.int1)
    ranks = tl.full((BLOCK_SIZE,), 0, tl.int32)
    for p in range(0, R):
        curval = tl.where(avail, vals, float("inf"))
        minv = tl.min(curval)
        tie = (curval == minv) & avail
        argmin_i = tl.min(tl.where(tie, offs, BLOCK_SIZE))
        ranks = tl.where(offs == argmin_i, p, ranks)
        avail = avail & (offs != argmin_i)
    tl.store(ranks_ptr + row * R + offs, ranks)


@triton.jit
def _gather_kernel(ranks_ptr, idx_ptr, R,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    r = tl.load(ranks_ptr + row * R + offs)
    tl.store(idx_ptr + row * R + offs, tl.where(r == BLOCK_SIZE, offs, r))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, R = x.shape
        mask = torch.empty((B, R), device=x.device, dtype=torch.int8)
        ranks = torch.empty((B, R), device=x.device, dtype=torch.int32)
        idx = torch.empty((B, R), device=x.device, dtype=torch.int64)
        BS = triton.next_power_of_2(R)
        _ge_mask_kernel[(B,)](x, mask, self.threshold, R, BLOCK_SIZE=BS)
        _ranks_kernel[(B,)](x, ranks, R, BLOCK_SIZE=BS)
        _gather_kernel[(B,)](ranks, idx, R, BLOCK_SIZE=BS)
        return mask, idx
