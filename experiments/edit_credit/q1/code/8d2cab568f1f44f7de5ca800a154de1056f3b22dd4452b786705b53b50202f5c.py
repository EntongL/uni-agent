import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Each program handles one row of length N along the last dim.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    y = tl.cos(e)
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        grid = (rows,)
        _softmax_cos_kernel[grid](x, out, n, BLOCK=triton.next_power_of_2(n))
        return out
