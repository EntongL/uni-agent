import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, W, OUT, n_elements, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    f = offs % in_features
    w = tl.load(W + f, mask=mask)
    res = tl.where(e > 0, e, w * e)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](x, self.prelu.weight, out, n_elements, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
