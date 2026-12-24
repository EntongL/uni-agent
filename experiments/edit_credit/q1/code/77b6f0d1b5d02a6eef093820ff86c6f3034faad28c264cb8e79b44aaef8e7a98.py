import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    y = tl.cos(tl.log(1.0 + x))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log1p_cos_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
