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
    # Sort x ascending using in-register pairwise passes (block size is a power of 2).
    for i in tl.static_range(1, BLOCK_N):
        for j in tl.static_range(0, BLOCK_N - i, 2):
            a = tl.where(offs == j, x, 0.0)
            b = tl.where(offs == j + 1, x, 0.0)
            lo = tl.minimum(a, b)
            hi = tl.maximum(a, b)
            x = x + tl.where(offs == j, lo - x, 0.0) + tl.where(offs == j + 1, hi - x, 0.0)
    if N % 2 == 0:
        m = N // 2
        a = tl.where(offs == m - 1, x, 0.0)
        b = tl.where(offs == m, x, 0.0)
        med = (a + b) / 2.0
    else:
        m = N // 2
        med = tl.where(offs == m, x, 0.0)
    y = tl.math.tanh(med)
    # y is a block with a single nonzero entry (the median); sum reduces it to a scalar.
    s = tl.sum(y, axis=0)
    o = tl.arange(0, 1)
    tl.store(Y + row + o, s + tl.zeros([1], dtype=x.dtype))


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
