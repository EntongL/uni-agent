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
    m = x >= threshold
    tl.store(mask_ptr + row * R + offs, m)


@triton.jit
def _argsort_kernel(x_ptr, idx_ptr, R,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(x_ptr + row * R + offs)
    order = tl.argsort(vals)
    tl.store(idx_ptr + row * R + offs, order)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, R = x.shape
        mask = torch.empty((B, R), device=x.device, dtype=torch.bool)
        idx = torch.empty((B, R), device=x.device, dtype=torch.int64)
        BS = triton.next_power_of_2(R)
        _ge_mask_kernel[(B,)](x, mask, self.threshold, R, BLOCK_SIZE=BS)
        _argsort_kernel[(B,)](x, idx, R, BLOCK_SIZE=BS)
        return mask, idx
