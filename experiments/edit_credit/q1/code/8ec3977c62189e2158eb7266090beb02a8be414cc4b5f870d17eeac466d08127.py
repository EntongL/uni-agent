import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_zeros_kernel(x_ptr, out_ptr, threshold, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    res = tl.where(x > threshold, x, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _gt_where_zeros_kernel[grid](x, out, self.threshold, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
