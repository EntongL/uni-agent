import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_softmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = tl.sqrt(x)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    out = exp / tl.sum(exp, axis=0)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        grid = (x.shape[0],)
        _sqrt_softmax_kernel[grid](x, out, n, BLOCK=256)
        return out
