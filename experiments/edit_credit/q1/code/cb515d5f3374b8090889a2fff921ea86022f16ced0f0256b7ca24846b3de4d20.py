import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    # Compute median via sorting using a selection approach.
    # For even N, median = average of the two middle order statistics.
    # We compute the k-th smallest for k = N//2 - 1 and k = N//2.
    # Use iterative min-removal (selection sort) which is fine for BLOCK_N=128.
    n = N
    half = n // 2
    # We need the (half-1)-th and half-th smallest (0-indexed).
    # Do selection: repeatedly find min, track when count reaches half-1 and half.
    work = vals
    result_lo = tl.zeros([1], dtype=tl.float32)
    result_hi = tl.zeros([1], dtype=tl.float32)
    found_lo = tl.zeros([1], dtype=tl.int32)
    found_hi = tl.zeros([1], dtype=tl.int32)
    for i in range(0, half):
        m = tl.min(work)
        # assign m to positions where work == m (only one needed)
        # track counts
        is_min = (work == m) & (mask)
        # decrement count by removing one occurrence
        # use a trick: set one min element to inf
        # find first index of min
        idx = tl.min(tl.where(is_min, cols, BLOCK_N))
        work = tl.where(cols == idx, float('inf'), work)
        if i == half - 2:
            result_lo = m
        if i == half - 1:
            result_hi = m
    if n % 2 == 0:
        med = (result_lo + result_hi) / 2.0
    else:
        med = result_hi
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
