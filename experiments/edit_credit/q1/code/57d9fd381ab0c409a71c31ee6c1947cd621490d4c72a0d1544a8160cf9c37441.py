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
    r = e >= 0.0
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _expm1_ge_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
