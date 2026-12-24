import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t = tl.math.tanh(x)
    # torch.fmod(t, 1.0) = t - trunc(t), trunc toward zero.
    # For t in (-1, 1): trunc(t) = 0 for |t| < 1, so result = t (with trunc guard).
    fl = tl.math.floor(t)
    trunc = tl.where(t >= 0.0, fl, fl + 1.0)
    r = t - trunc
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
