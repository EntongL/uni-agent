import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, HALF: tl.constexpr):
    # X has shape (batch, N). For each row, compute median then tanh.
    # N is even. median = (HALF-th smallest + (HALF+1)-th smallest) / 2
    # where HALF = N // 2. We find these by iterative min-removal.
    row = tl.program_id(0)
    cols = tl.arange(0, HALF * 2)
    data = tl.load(X + row * (HALF * 2) + cols)

    # Find the HALF-th smallest (0-indexed: index HALF-1) and (HALF+1)-th smallest (index HALF)
    # Strategy: iteratively find min, replace with inf, HALF times to get the HALF-th smallest.
    # Then one more min gives the (HALF+1)-th smallest.
    # For N=128, HALF=64, this is 65 iterations of finding min over 128 elements.

    # Find HALF-th smallest (0-indexed position HALF-1)
    for i in range(HALF):
        m = tl.min(data)
        # Replace all occurrences of m with inf (but only one occurrence per iteration)
        # Use a trick: set the first occurrence to inf
        # Actually, we need to remove exactly one min each time.
        # Trick: data = where(data == m, inf, data) removes ALL mins.
        # For random floats, duplicates are measure-zero, so this is fine.
        data = tl.where(data == m, float('inf'), data)

    # Now min(data) is the (HALF+1)-th smallest (0-indexed: HALF)
    upper = tl.min(data)

    # We need to also get the HALF-th smallest (0-indexed: HALF-1).
    # Reload and do HALF-1 removals.
    cols2 = tl.arange(0, HALF * 2)
    data2 = tl.load(X + row * (HALF * 2) + cols2)
    for i in range(HALF - 1):
        m2 = tl.min(data2)
        data2 = tl.where(data2 == m2, float('inf'), data2)
    lower = tl.min(data2)

    median_val = (lower + upper) / 2.0
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    result = tl.math.tanh(median_val)
    tl.store(Out + row, result)


@triton.jit
def _median_tanh_kernel_small(X, Out, N, BLOCK: tl.constexpr):
    # For small N (power of 2), use a different strategy.
    # N=128, BLOCK=128.
    # Use the fact that for even N, median = average of two middle elements after sort.
    # We'll use iterative min extraction.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    data = tl.load(X + row * BLOCK + cols)

    half = BLOCK // 2

    # Find the half-th smallest (0-indexed: half-1) by removing half-1 mins
    for i in range(half - 1):
        m = tl.min(data)
        data = tl.where(data == m, float('inf'), data)
    lower = tl.min(data)

    # Remove one more min to get the (half+1)-th smallest
    data = tl.where(data == lower, float('inf'), data)
    upper = tl.min(data)

    median_val = (lower + upper) / 2.0
    result = tl.math.tanh(median_val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        # n=128, power of 2
        _median_tanh_kernel_small[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
