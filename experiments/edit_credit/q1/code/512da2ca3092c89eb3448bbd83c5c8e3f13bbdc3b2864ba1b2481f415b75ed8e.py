import torch
import triton
import triton.language as tl


@triton.jit
def _atan_series(y, N: tl.constexpr):
    # atan(y) via alternating series; converges fast when |y| is small
    y2 = y * y
    term = y
    s = term
    for k in range(1, N):
        term = -term * y2
        s = s + term / (2 * k + 1)
    return s


@triton.jit
def _acos_remainder_kernel(x_ptr, out_ptr, n, input_size, BLOCK: tl.constexpr):
    # fixed grid of 256 programs; loop tiles with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    for pid in range(0, num_progs):
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # reduce to |x| in [0,1]; acos(x) = pi - acos(-x) for x < 0
        ax = tl.abs(x)
        # t = sqrt((1 - ax) / (1 + ax)) in [0, 1]; acos(ax) = 2 * atan(t)
        t = tl.sqrt((1.0 - ax) / (1.0 + ax))
        # choose argument with small magnitude for fast series convergence
        # if t <= 1/sqrt(2): use t directly; else use u = (t-1)/(t+1) with pi/4 offset
        use_direct = t <= 0.7071067811865476
        u = (t - 1.0) / (t + 1.0)
        arg = tl.where(use_direct, t, u)
        base = tl.where(use_direct, 0.0, 0.7853981633974483)
        atan_t = base + _atan_series(arg, 60)
        acos_ax = 2.0 * atan_t
        # restore sign: acos(x) = acos(ax) if x >= 0 else pi - acos(ax)
        a = tl.where(x >= 0, acos_ax, 3.141592653589793 - acos_ax)
        # torch.remainder(a, d) = a - d * floor(a / d), d > 0
        q = tl.math.floor(a / input_size)
        r = a - input_size * q
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _acos_remainder_kernel[grid](
            x, out, n, self.input_size, BLOCK=BLOCK
        )
        return out
