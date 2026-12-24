import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _threshold_mask_kernel(X, Out, N, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    res = tl.where(x > threshold, x, tl.zeros((), dtype=x.dtype))
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _threshold_mask_kernel[grid](x, out, N, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
