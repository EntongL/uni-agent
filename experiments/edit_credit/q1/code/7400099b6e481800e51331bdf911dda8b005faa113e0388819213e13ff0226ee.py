import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_silu_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    # avoid inf - inf when all masked; but at least one valid element exists
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    p = e / s
    # SiLU(p) = p * sigmoid(p)
    sig = tl.sigmoid(p)
    y = p * sig
    obase = OUT + row * N
    tl.store(obase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_silu_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
