import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_kernel(X, Out, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    result = tl.where(x > threshold, x, 0)
    tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _gt_where_kernel[grid](x, out, self.threshold, BLOCK=BLOCK)
        return out
