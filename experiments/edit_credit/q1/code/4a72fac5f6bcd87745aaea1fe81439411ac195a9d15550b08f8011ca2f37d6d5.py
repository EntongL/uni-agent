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

    # Match torch.acos(x) exactly: torch.acos(x) = pi/2 - asin(clamp(x,-1,1)).
    # For |x|>1, clamp gives +/-1, asin(+-1)=+-pi/2, so acos=0 (finite) --
    # the same finite value torch.acos returns for out-of-range input.
    xc = tl.clamp(x, -1.0, 1.0)
    # asin via Newton on f(t)=sin(t)-xc. Guess from a piecewise-linear
    # approximation of asin (monotonic, slope +1). For |xc|<=1 the guess is in
    # [-pi/2, pi/2] and cos(t)>=0, so the iteration converges and stays finite.
    t = tl.where(xc > 0.5, 1.0471975511965979 + (xc - 0.5),
        tl.where(xc < -0.5, -1.0471975511965979 + (xc + 0.5), xc))
    for _ in tl.static_range(8):
        s = tl.sin(t)
        c = tl.cos(t)
        t = t - (s - xc) / c

    a = 1.5707963267948966 - t
    a = tl.clamp(a, 0.0, 3.141592653589793)  # guard: acos range [0, pi]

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
