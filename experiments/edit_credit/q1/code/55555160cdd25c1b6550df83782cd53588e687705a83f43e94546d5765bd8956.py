import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_ge_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.math.expm1(x)
    res = (y >= 0.0).to(x.dtype)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_ge_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
