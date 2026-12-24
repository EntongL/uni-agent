import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, Rows, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid % Rows
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    softmax = exp / tl.sum(exp, axis=0)
    out = tl.cos(softmax)
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[self.dim]
        rows = x.numel() // n
        BLOCK = triton.next_power_of_2(n)
        _softmax_cos_kernel[(rows,)](x, out, rows, n, BLOCK=BLOCK)
        return out
