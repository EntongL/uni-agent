import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_round_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    # round-half-to-even; tanh in [-1,1] so result in {-1, 0, 1}
    y = tl.where(y >= 0.5, 1.0, tl.where(y <= -0.5, -1.0, 0.0))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _tanh_round_kernel[grid](x, out, n, BLOCK=block)
        return out
