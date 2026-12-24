import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rne_kernel(xp, op, N, BS: tl.constexpr):
    base = tl.program_id(0) * BS
    o = tl.arange(0, BS)
    m = (base + o) < N
    x = tl.load(xp + base + o, mask=m)
    f = x - tl.floor(x)
    r = tl.floor(x + 0.5)
    h = (f == 0.5).to(tl.float32)
    d = ((tl.floor(x) % 2.0) == 1.0).to(tl.float32)
    y = tl.where(h * d == 1.0, tl.floor(x), r)
    tl.store(op + base + o, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        op = torch.empty_like(x)
        BS = 1024
        G = (N + BS - 1) // BS
        _rne_kernel[(G,)](x, op, N, BS=BS)
        return op
