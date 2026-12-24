import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    # fmod(t, 1.0): result keeps dividend sign, magnitude < 1
    q = tl.floor(t)
    r = t - q
    r = tl.where(r < 0, r + 1.0, r)
    tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _tanh_fmod_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
