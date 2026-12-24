import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel_v5(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))

    half = N // 2  # we want a[half-1], the lower-middle (0-indexed half-1)

    # Value-domain binary search for the threshold T such that
    # #{x <= T} >= half  and  #{x < T} < half.
    # Then a[half-1] = max { x : x <= T }.
    vmin = tl.min(x, axis=0)
    vmax = tl.max(x, axis=0)
    lo = vmin
    hi = vmax
    for _ in range(64):
        mid = lo + (hi - lo) / 2
        count_le = tl.sum(tl.where(x <= mid, 1, 0), axis=0)
        if count_le < half:
            lo = mid
        else:
            hi = mid
    # a[half-1] = max { x : x <= hi }  (hi is the smallest value with count_le >= half)
    a_lower = tl.max(tl.where(x <= hi, x, float('-inf')), axis=0)
    result = tl.math.tanh(a_lower)
    tl.store(Out + row, result)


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
        out = torch.empty(batch, device=x.device, dtype=x.dtype)
        BLOCK_N = _next_pow2(n)
        _median_tanh_kernel_v5[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
