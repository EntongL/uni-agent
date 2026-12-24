import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # load full row
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # masked elements contribute 0 to sum
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    softmax = exp / total
    result = tl.cos(softmax)
    tl.store(Out + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _softmax_cos_kernel[(rows,)](x, out, N, BLOCK=BLOCK)
        return out
