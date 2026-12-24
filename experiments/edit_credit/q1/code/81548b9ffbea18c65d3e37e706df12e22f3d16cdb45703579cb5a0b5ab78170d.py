import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + base + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    out = tl.exp(s)
    tl.store(Out + base + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        BLOCK_N = triton.next_power_of_2(n)
        _softmax_exp_kernel[(rows,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
