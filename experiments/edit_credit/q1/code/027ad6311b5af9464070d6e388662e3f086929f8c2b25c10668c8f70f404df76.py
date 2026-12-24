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

    # Piecewise linear initial guess for acos(x), monotonic with slope -1.
    #   x > 0.5 : a = pi/3 - (x - 0.5)
    #   x < -0.5: a = 2*pi/3 - (x + 0.5)
    #   else    : a = pi/2 - x
    a = tl.where(x > 0.5, 1.0471975511965979 - (x - 0.5),
        tl.where(x < -0.5, 2.0943951023931957 - (x + 0.5),
                 1.5707963267948966 - x))

    for _ in tl.static_range(5):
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
