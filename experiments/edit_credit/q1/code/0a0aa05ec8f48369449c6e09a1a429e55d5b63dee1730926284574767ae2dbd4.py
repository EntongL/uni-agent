import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = X + row * N
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    # In-register bitonic sort of x (ascending). Fully block-based ops only (no scalar
    # accumulator / reduction), which this backend supports. The inner loop is unrolled at
    # runtime (range), not tl.static_range, to keep the compiled op count small.
    for k in range(2, BLOCK_N + 1, 2):
        for j in range(k // 2, 0, -2):
            partner = offs ^ j
            xj = tl.where(offs == partner, x, 0.0)
            up = ((offs // j) & 1) == 0
            both_up = up & (xj < x)
            x = tl.where(both_up, xj, x)
            xj = tl.where(offs == partner, x, 0.0)
            both_down = (not up) & (x < xj)
            x = tl.where(both_down, xj, x)

    if N % 2 == 0:
        m = N // 2
        a = tl.where(offs == m - 1, x, 0.0)
        b = tl.where(offs == m, x, 0.0)
        med = (a + b) / 2.0
    else:
        m = N // 2
        med = tl.where(offs == m, x, 0.0)
    y = tl.math.tanh(med)
    s = tl.sum(y, axis=0)
    one = tl.arange(0, 1)
    tl.store(Y + row + one, s + tl.zeros([1], dtype=x.dtype))


def _next_pow2(n):
    return max(2, triton.next_power_of_2(n))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_N = _next_pow2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
