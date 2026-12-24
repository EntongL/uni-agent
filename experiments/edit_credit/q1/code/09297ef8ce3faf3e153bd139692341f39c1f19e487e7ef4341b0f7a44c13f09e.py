import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_kernel(X, Out, threshold, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    offs = idx * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(X + offs)
    result = tl.where(vals > threshold, vals, 0.0)
    tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _gt_where_kernel[grid](x, out, self.threshold, BLOCK=BLOCK)
        return out
