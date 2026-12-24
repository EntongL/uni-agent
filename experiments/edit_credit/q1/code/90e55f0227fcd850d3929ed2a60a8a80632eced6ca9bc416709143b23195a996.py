import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    # tanh via stable exp form: tanh(x) = sign(x) * (1 - 2 * exp(-2*|x|))
    ax = tl.abs(x)
    sgn = tl.where(x >= 0, 1.0, -1.0)
    t = sgn * (1.0 - 2.0 * tl.exp(-2.0 * ax))
    m = tl.max(t, 0)
    e = tl.exp(t - m)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(OUT + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = x.shape[0]
        N = x.numel() // rows
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(rows,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shape)
