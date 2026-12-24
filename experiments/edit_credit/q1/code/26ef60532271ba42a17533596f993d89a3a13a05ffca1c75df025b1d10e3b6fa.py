import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('inf'))
    # median of N elements (N even) = mean of the two middle values
    # find the (N//2)-th smallest value via counting
    half = N // 2
    # count how many elements are less than x at each position
    # use a selection approach: sort via repeated min is expensive;
    # instead compute median by counting for each candidate.
    # Simpler: use tl.sort if available, else do selection.
    # We'll do a binary-search-free approach: compute the two order stats
    # by counting for each element how many are <= it.
    # For even N, median = (a[(N/2)-1] + a[N/2]) / 2 in sorted order.
    # Use a counting-based selection:
    # For each element x_i, rank_i = sum_j (x_j < x_i) + 0.5*sum_j(x_j == x_i)
    # The elements with rank in [half-1, half] (0-indexed) are the middle two.
    # Simpler robust approach: iterative min-removal is too slow.
    # Use tl.where based selection with a large enough block.
    # We'll compute median by: for threshold t, count elements < t.
    # Do a bit-level binary search on the value range.
    # Given values are randn, range is bounded; use 32-bit float binary search.
    vmin = tl.min(x, axis=0)
    vmax = tl.max(x, axis=0)
    # binary search on float bits for the half-th order statistic
    lo = vmin
    hi = vmax
    for _ in range(32):
        mid = (lo + hi) / 2
        count_less = tl.sum(tl.where(x < mid, 1, 0), axis=0)
        if count_less < half:
            lo = mid
        else:
            hi = mid
    # lo is approx the half-th smallest (0-indexed half-1 boundary)
    # The two middle values: a[half-1] and a[half]
    # a[half-1] = largest value with count_less <= half-1  -> approx lo
    # a[half] = smallest value with count_less >= half
    # Refine: a[half-1] = max of elements <= lo region; a[half] = min of elements >= hi region
    # Use: lower_mid = max{x : x <= lo}, upper_mid = min{x : x >= hi}
    lower_mid = tl.max(tl.where(x <= lo, x, float('-inf')), axis=0)
    upper_mid = tl.min(tl.where(x >= hi, x, float('inf')), axis=0)
    median = (lower_mid + upper_mid) / 2
    result = tl.math.tanh(median)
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
        _median_tanh_kernel[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
