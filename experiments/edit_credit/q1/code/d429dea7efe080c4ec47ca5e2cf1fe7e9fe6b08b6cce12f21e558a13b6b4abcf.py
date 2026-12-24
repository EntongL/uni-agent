import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_sigmoid_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    xc = tl.math.ceil(x)
    # sigmoid(ceil(x)) analytically stable across integer ceiling domains
    r = tl.math.exp(-xc)
    val = r / (1.0 + r)
    tl.store(OUT + offs, val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _ceil_sigmoid_kernel[grid](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
