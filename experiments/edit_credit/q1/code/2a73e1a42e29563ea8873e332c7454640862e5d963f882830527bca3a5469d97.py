import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = tl.clamp(x, -1.0, 1.0)

    # Piecewise initial guess for acos(x), then Newton refine.
    pos = x > 0.0
    # positive: acos(x) ~ (pi/4)(1 - x)
    # negative: acos(x) ~ pi - (pi/4)(1 + x)
    a = tl.where(pos, 0.7853981633974483 * (1.0 - x),
                 3.141592653589793 - 0.7853981633974483 * (1.0 + x))

    for _ in tl.static_range(4):
        s = tl.sin(a)
        c = tl.cos(a)
        a = a - (s - x) / c

    a = tl.where(mask, a, float('-inf'))
    mx = tl.max(a, axis=0)
    e = tl.exp(a - mx)
    e = tl.where(mask, e, 0.0)
    sm = tl.sum(e, axis=0)
    out = tl.log(e / sm)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _acos_log_softmax_kernel[(rows,)](
            x, out, N, BLOCK=BLOCK, num_warps=4
        )
        return out
