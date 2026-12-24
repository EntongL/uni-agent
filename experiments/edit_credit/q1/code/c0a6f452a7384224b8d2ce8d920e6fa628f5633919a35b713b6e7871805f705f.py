import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    # One program per row. Compute the per-row median exactly via selection rank
    # (histogram of pairwise comparisons) instead of a full in-register sort, which
    # is both too heavy and numerically fragile. For an even row length the median is
    # the average of the two central order statistics, recovered by summing all values
    # below each candidate threshold.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    # Only the first N lanes are real; padded lanes must not contribute to sums.
    x = tl.where(mask, x, 0.0)

    # C[i, j] = 1 when x[i] > x[j]. A lane i that is strictly greater than exactly
    # (N - k) lanes sits at rank (N - k - 1) in ascending order.
    gt = tl.where(x[:, None] > x[None, :], 1, 0)
    less_count = tl.sum(gt, axis=1)

    if N % 2 == 0:
        # Median = mean of order statistics at 0-based positions (N/2 - 1) and (N/2).
        k = N // 2
        w = tl.where(less_count == N - k, 1, 0) + tl.where(less_count == N - k + 1, 1, 0)
        med = tl.sum(x * w, axis=0) / 2.0
    else:
        # Odd length: median is the single order statistic at position N // 2.
        k = N // 2
        w = tl.where(less_count == N - k - 1, 1, 0)
        med = tl.sum(x * w, axis=0)

    y = tl.math.tanh(med)
    one = tl.arange(0, 1)
    tl.store(Y + row + one, y + tl.zeros([1], dtype=x.dtype))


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
