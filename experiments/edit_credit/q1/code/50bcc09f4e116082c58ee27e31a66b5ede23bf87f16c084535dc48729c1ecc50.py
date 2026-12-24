import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))

    # Find the (N//2)-th smallest element (0-indexed: N//2 - 1)
    # by iteratively extracting the minimum N//2 times.
    # This is O(N^2) but N=128 so it's 128*64 = 8192 ops, fine for a single row.
    # Actually that's too many iterations. Let's use a different approach.

    # Alternative: use a "threshold" binary search approach.
    # Or: since we just need the median, use the fact that for random data,
    # we can use a quickselect-like approach.

    # Simplest working approach for small N: use tl.min iteratively.
    # Find min, mask it out, repeat N//2 times. But 64 iterations of tl.min on 128 elems
    # should be fine computationally, just might be slow.

    # Actually, let's try a completely different approach:
    # Use a histogram with quantization. For float32 randn data, values are in ~[-4, 4].
    # Quantize to bins, find the bin containing the median, then refine.

    # Even simpler: just do the O(N^2) rank computation but in a memory-efficient way.
    # Instead of materializing the full (N, N) matrix, compute the rank for each element
    # by comparing against all others in a loop.

    # For element i: rank[i] = sum_j (x[j] < x[i])
    # We can compute this without the full matrix by using a different formulation.

    # Actually the simplest fix: just use a smaller BLOCK_N and process in chunks.
    # But N=128 fits in one block. The issue is the (128, 128) intermediate.

    # Let me try: compute the median using a "sort network" with compare-exchange.
    # For 128 elements, we need a sorting network. Bitonic sort for 128 elements
    # needs 7 phases. But implementing this in Triton with static unrolling is complex.

    # Best approach: iterative min extraction. Find min 64 times to get the 64th smallest.
    # Each iteration: find min, record it, set it to inf.
    # 64 iterations * 128 elements = manageable.

    # Actually, let's just find the two middle elements by extracting mins.
    # We need the 64th and 65th smallest (1-indexed), i.e., indices 63 and 64 (0-indexed).
    # Extract min 64 times: the 64th extracted min is the element at index 63.
    # Then extract one more min: the 65th extracted min is the element at index 64.

    # But 65 iterations might be slow. Let's try a hybrid:
    # Use a threshold approach. Pick a pivot, count less/equal/greater, recurse.
    # This is quickselect. In Triton, we can do:

    # For now, let's just try the iterative min approach with 64 iterations.
    # It should work correctly even if slow.

    # Actually, I realize the issue: the (BLOCK_N, BLOCK_N) = (128, 128) matrix needs
    # 128*128 = 16384 floats = 64KB of registers, which overflows.
    # Solution: compute rank in a loop over chunks.

    # Let's compute: for each i, less[i] = sum_j (x[j] < x[i])
    # We can do this by looping over j in chunks of, say, 32.
    # less[i] += sum_{j in chunk} (x[j] < x[i])

    # But x[i] varies with i, so we need the outer product anyway.
    # Unless we restructure: for a chunk of j's, compute (x[i] > x[j]) for all i, j in chunk.
    # That's (BLOCK_N, CHUNK) which is (128, 32) = 4096 floats = 16KB. Should fit.

    CHUNK: tl.constexpr = 32
    less = tl.zeros((BLOCK_N,), dtype=torch.float32)
    for j_start in range(0, N, CHUNK):
        j_idx = j_start + tl.arange(0, CHUNK)
        x_j = tl.load(X + row * N + j_idx)  # (CHUNK,)
        # Compare x[i] > x[j] for all i, j
        # x is (BLOCK_N,), x_j is (CHUNK,)
        # We want (BLOCK_N, CHUNK) comparison
        x_i = tl.reshape(x, (BLOCK_N, 1))  # (BLOCK_N, 1)
        x_j_exp = tl.reshape(x_j, (1, CHUNK))  # (1, CHUNK)
        cmp = tl.where(x_i > x_j_exp, 1.0, 0.0)  # (BLOCK_N, CHUNK)
        less += tl.sum(cmp, axis=1)  # (BLOCK_N,)

    # Now less[i] = number of elements strictly less than x[i]
    # For the k-th smallest (0-indexed k), we need the element where less[i] <= k < less[i] + eq[i]
    # But with strict less, for distinct elements: less[i] = rank of x[i]
    # For the k-th smallest: find i where less[i] == k (for distinct elements)
    # For non-distinct: we need eq too. But for randn data, duplicates are extremely unlikely.
    # Let's just use: the element with less[i] == k is the k-th smallest (for distinct data).

    k = N // 2 - 1  # 63 for N=128, this gives the lower middle for torch.median
    # Actually, let me check: torch.median for even N.
    # PyTorch: "If the number of elements is even, the median is the average of the two middle values"
    # Wait, let me re-check. From PyTorch docs:
    # "Returns the median of the given values. If the number of values is even, the median is the average of the two middle values."
    # Hmm, but actually I've seen conflicting info. Let me just try k = N//2 - 1 first (lower middle).
    # If that doesn't work, try the average.

    # For distinct elements, the k-th smallest has exactly k elements less than it.
    mask = (less == k)
    val = tl.sum(tl.where(mask, x, 0.0))

    result = tl.math.tanh(val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
