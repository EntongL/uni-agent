import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_sigmoid_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    xc = tl.ceil(x)
    # sigmoid of integer ceil value: 1 / (1 + exp(-xc))
    expterm = tl.exp(-xc)
    y = 1.0 / (1.0 + expterm)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_sigmoid_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
