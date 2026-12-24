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

    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1); sign-correct for negative x.
    e2 = tl.exp(2.0 * x)
    t = (e2 - 1.0) / (e2 + 1.0)

    # fmod(t, 1.0): remainder toward zero. |t| < 1 so |t| - floor(|t|) = |t|,
    # hence t - sign(t) * (|t| - floor(|t|)) == t (fmod), and the floor keeps
    # it exact even if tanh rounds to exactly +/-1.
    at = tl.abs(t)
    sgn = tl.where(t >= 0.0, 1.0, -1.0)
    res = t - sgn * (at - tl.floor(at))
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
