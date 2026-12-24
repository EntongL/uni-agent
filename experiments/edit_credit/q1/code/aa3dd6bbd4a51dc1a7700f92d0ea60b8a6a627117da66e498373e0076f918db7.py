import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # tanh(x) = 2*sigmoid(2x) - 1  (stable, sign-correct, no tl.exp / tl.sign)
    t = 2.0 * tl.sigmoid(2.0 * x) - 1.0

    # IEEE fmod(t, 1.0): remainder toward zero, sign follows t.
    # For |t| < 1: t - sign(t)*floor(|t|) == t exactly.
    at = tl.abs(t)
    sgn = tl.where(t >= 0.0, 1.0, -1.0)
    res = t - sgn * tl.floor(at)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
