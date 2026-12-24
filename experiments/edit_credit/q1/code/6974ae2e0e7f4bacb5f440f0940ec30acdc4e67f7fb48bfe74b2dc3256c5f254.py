import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X has shape (batch, N=128). For each row, compute median then tanh.
    # torch.median for even N=128: average of 64th and 65th smallest (1-indexed)
    # i.e., 0-indexed positions 63 and 64.
    #
    # Approach: threshold-based partition.
    # 1. Find initial threshold t = mean of all elements.
    # 2. Count elements <= t. If count > 64, threshold is too high, lower it.
    #    If count < 64, threshold is too low, raise it.
    # 3. Iterate until we can identify the two middle elements.
    #
    # Better approach: Use the "odd-even transposition sort" (bitonic sort) idea.
    # For N=128, a full sort takes log2(128)^2 / 2 = 49 comparison-exchange steps.
    # But we only need the median, not a full sort.
    #
    # Simplest correct approach in Triton:
    # Load all 128 elements. Use a "selection by threshold" method:
    # - Start with lo=min, hi=max
    # - For ~30 iterations: mid=(lo+hi)/2, count=sum(x<=mid)
    #   If count>=64: hi=mid (answer is in lower half)
    #   Else: lo=mid (answer is in upper half)
    # - After convergence, lo and hi bracket the median.
    # - Then extract exact values.
    #
    # Problem: this gives approximate median, not exact.
    #
    # Let me try the most straightforward approach that should work:
    # Load data, compute for each element its "less-than count" using
    # a broadcast comparison. For N=128, this is a 128x128 comparison.
    # In Triton, we can do this by loading the data as a 2D tensor.

    row = tl.program_id(0)
    # Load the row as a 1D vector of 128 elements
    cols = tl.arange(0, BLOCK)
    data = tl.load(X + row * BLOCK + cols)

    # Compute rank of each element: number of elements strictly less than it
    # rank[i] = sum_j (data[j] < data[i])
    # In Triton, we can compute this as:
    # less_matrix = data[None, :] < data[:, None]  # 128x128 boolean
    # ranks = sum(less_matrix, axis=1)  # 128-vector
    # The 64th smallest has rank 63, the 65th has rank 64.
    # median = (data[rank==63] + data[rank==64]) / 2

    # But 128x128 = 16384 elements might be too much for registers.
    # Let's try it - Triton should handle it with shared memory.

    # Actually, let's use a simpler O(N) approach per iteration:
    # Iterative min removal, but this time let's make sure the loop works.
    # The key insight: in Triton, tl.min reduces a vector to a scalar.
    # tl.where creates a new vector. This should work in a loop.

    # Let me try with explicit unrolling hint or a different loop structure.
    # Use a while-loop style with a counter.

    # Actually, let me just try the 2D approach. 128x128 bool = 16K bytes, should be fine.
    less = (data[:, None] > data[None, :]).to(data.dtype)
    ranks = tl.sum(less, axis=1)  # rank[i] = number of elements greater than data[i]
    # rank 0 = max, rank 127 = min
    # 64th smallest (0-indexed 63) has rank 128-1-63 = 64 (number of elements greater)
    # 65th smallest (0-indexed 64) has rank 128-1-64 = 63

    # Wait, let me be more careful:
    # ranks[i] = number of j such that data[j] > data[i]
    # The maximum has ranks=0, the minimum has ranks=127.
    # The k-th smallest (0-indexed) has ranks = 127 - k.
    # 64th smallest (k=63): ranks = 127-63 = 64
    # 65th smallest (k=64): ranks = 127-64 = 63

    # Find elements with rank 64 and 63
    # For unique values, exactly one element has each rank.
    val_at_rank64 = tl.sum(tl.where(ranks == 64, data, 0.0))
    val_at_rank63 = tl.sum(tl.where(ranks == 63, data, 0.0))

    median_val = (val_at_rank64 + val_at_rank63) / 2.0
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
        _median_tanh_kernel[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
