import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_zeros_kernel(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    cond = x > threshold
    res = tl.where(cond, x, tl.zeros_like(x))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gt_where_zeros_kernel[grid](x, out, N, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
