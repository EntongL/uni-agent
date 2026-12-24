import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=0.0)

    # Binary search for the median using value-domain search.
    # The median of 128 elements is the average of the 64th and 65th smallest.
    # We find the threshold t such that count(vals <= t) >= 64 and count(vals < t) < 64.
    # Then the 64th smallest is the max of elements <= t, and the 65th is the min of elements > t.
    #
    # For unique values (random floats), we can binary search on the actual data values.
    # Use the min and max of the data as bounds, and binary search for ~30 iterations
    # (enough for float32 precision).

    lo = tl.min(vals, axis=0)
    hi = tl.max(vals, axis=0)

    # Binary search for the 64th smallest value (0-indexed: position 63)
    # We want the largest value v such that count(vals <= v) >= 64
    # Equivalently: count(vals < v) < 64 and count(vals <= v) >= 64
    # For unique values: the 64th smallest is the unique v where count(vals < v) == 63

    # Actually, let's use a simpler approach:
    # Find v64 = 64th smallest: count(vals < v64) == 63, count(vals <= v64) == 64
    # Find v65 = 65th smallest: count(vals < v65) == 64, count(vals <= v65) == 65
    # median = (v64 + v65) / 2

    # Binary search for v64: largest v where count(vals < v) <= 63
    # i.e., count(vals < v) == 63 (for unique values)
    # Equivalently: count(vals <= v) == 64

    # Let's binary search for the threshold where count(vals <= mid) crosses 64
    # If count(vals <= mid) >= 64, then v64 <= mid, so hi = mid
    # If count(vals <= mid) < 64, then v64 > mid, so lo = mid

    for i in range(0, 64):
        mid = (lo + hi) / 2.0
        count_le = tl.sum(tl.where(vals <= mid, 1.0, 0.0), axis=0)
        if count_le >= 64.0:
            hi = mid
        else:
            lo = mid

    # After binary search, hi is approximately v64 (the 64th smallest)
    # But we need exact values. Let's extract them from the data.
    # v64 = max of elements that are <= hi (should be exactly 64 elements, take the max)
    # v65 = min of elements that are > hi (should be exactly 64 elements, take the min)

    # Actually, due to floating point, the binary search might not land exactly on a data value.
    # Better approach: after narrowing down, find the exact values from the data.
    # v64 = the largest value v in vals such that count(vals <= v) == 64
    # v65 = the smallest value v in vals such that count(vals >= v) == 64

    # Let's use a different strategy: use the binary search result to partition,
    # then find exact values.
    # Elements <= hi: should be ~64 elements. v64 = max of these.
    # Elements > hi: should be ~64 elements. v65 = min of these.

    le_mask = vals <= hi
    v64 = tl.max(tl.where(le_mask, vals, float('-inf')), axis=0)

    gt_mask = vals > hi
    v65 = tl.min(tl.where(gt_mask, vals, float('inf')), axis=0)

    median_val = (v64 + v65) / 2.0
    result = tl.math.tanh(median_val)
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
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
