import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_ge_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x) - 1.0
    ge = e >= 0.0
    tl.store(OUT + offs, ge, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _expm1_ge_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
