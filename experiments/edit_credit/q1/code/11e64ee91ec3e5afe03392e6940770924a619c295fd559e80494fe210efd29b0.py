import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_zeros_kernel(X, OUT, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    cond = x > threshold
    out = tl.where(cond, x, tl.zeros((), dtype=x.dtype))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gt_where_zeros_kernel[grid](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
