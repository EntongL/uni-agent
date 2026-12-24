import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_kernel(X, Out, threshold, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    cond = x > threshold
    res = tl.where(cond, x, 0.0)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gt_where_kernel[grid](x, out, self.threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
