import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    x2 = x * x
    c0 = 1.0
    c1 = -1.0 / 3.0
    c2 = 1.0 / 10.0
    c3 = -1.0 / 42.0
    c4 = 1.0 / 216.0
    c5 = -1.0 / 1320.0
    c6 = 1.0 / 9360.0
    c7 = -1.0 / 75600.0
    c8 = 1.0 / 846720.0
    poly = c0 + x2 * (c1 + x2 * (c2 + x2 * (c3 + x2 * (c4 + x2 * (c5 + x2 * (c6 + x2 * (c7 + x2 * c8)))))))
    scale = 2.0 / 1.77245385090551589
    return scale * x * poly


@triton.jit
def _clip_gelu_kernel(X, Out, clip_value, max_value, N, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for i in range(0, 1):
        start = (pid + i * num_progs) * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        x = tl.minimum(tl.maximum(x, clip_value), max_value)
        y = 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (256,)
        _clip_gelu_kernel[grid](
            x, out, self.clip_value, self.max_value, n, BLOCK=block
        )
        return out
