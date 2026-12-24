import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    work = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    n = N
    half = n // 2
    # For even n: median = avg of 0-indexed (half-1) and half => remove (half+1) smallest, take last two.
    # For odd n:  median = 0-indexed half => remove (half+1) smallest, take last one.
    lo = tl.zeros((), dtype=tl.float32)
    hi = tl.zeros((), dtype=tl.float32)
    for i in range(0, half + 1):
        m = tl.min(work)
        idx = tl.min(tl.where(work == m, cols, BLOCK_N))
        work = tl.where(cols == idx, float('inf'), work)
        lo = hi
        hi = m
    if n % 2 == 0:
        med = (lo + hi) / 2.0
    else:
        med = hi
    res = tl.math.tanh(med)
    tl.store(out_ptr + row, res)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty((batch,), device=x.device, dtype=torch.float32)
        BLOCK_N = _next_pow2(n)
        _median_tanh_kernel[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
