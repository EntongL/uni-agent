import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    work = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    # Robust median: for each candidate, compute its rank.
    # rank(v) = number of elements strictly less than v.
    # The lower median is the element with rank == N//2 - 1 (0-based) for even,
    # and the element with rank == N//2 for odd.
    # Instead of selection, compute median by: for each element e,
    #   less = sum(work < e), greater = sum(work > e)
    # e is a median candidate if less <= N//2 and greater <= N//2.
    # For even N there are two; average them.
    # Compute less-count matrix is O(N^2); do it via broadcast.
    less = tl.sum((work[None, :] < work[:, None]).to(tl.int32), axis=1)
    # less[i] = number of elements strictly less than work[i]
    half = N // 2
    if N % 2 == 0:
        # lower median: smallest value with less >= half-1  -> element with less == half-1
        # upper median: element with less == half
        # Pick values:
        lo_val = tl.min(tl.where(less == (half - 1), work, float('inf')))
        hi_val = tl.min(tl.where(less == half, work, float('inf')))
        med = (lo_val + hi_val) / 2.0
    else:
        med = tl.min(tl.where(less == half, work, float('inf')))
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
