import torch
import triton
import triton.language as tl


@triton.jit
def _square_median_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('inf'))
    sq = x * x
    # median of even-length N: average of the two middle order statistics.
    # For N=128, the two middles are the 64th and 65th smallest (0-indexed 63,64).
    # Use rank-based selection: count how many elements are <= candidate.
    # Simpler: sort via repeated min is expensive; instead compute median by
    # counting. For a fixed even N, median = (kth + (k+1)th)/2 where k=N//2.
    # We find the kth smallest by counting elements strictly less.
    # Approach: for each element, count how many are less than it.
    # kth smallest value = the value whose "number of elements less than it" == k-1
    # and "number of elements <= it" >= k.
    # We compute for the two middle ranks.
    less = tl.sum((sq[None, :] < sq[:, None]).to(tl.int32), axis=1)
    leq = tl.sum((sq[None, :] <= sq[:, None]).to(tl.int32), axis=1)
    k = N // 2  # 64
    # kth smallest (1-indexed k): elements where less < k and leq >= k
    is_kth = (less < k) & (leq >= k)
    is_k1th = (less < k + 1) & (leq >= k + 1)
    kth_val = tl.min(tl.where(is_kth, sq, float('inf')))
    k1th_val = tl.min(tl.where(is_k1th, sq, float('inf')))
    median = (kth_val + k1th_val) * 0.5
    tl.store(Out + row, median)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _square_median_kernel[(M,)](x, out, N, BLOCK_N=N)
        return out
