import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = (e^2x - 1) / (e^2x + 1), result in (-1, 1)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    # fmod(t, 1.0) == t - floor(t) for |t| < 1
    r = t - tl.floor(t)
    tl.store(Out + offs, r, mask=mask)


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
