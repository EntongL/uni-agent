import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # Pad with +inf so padded lanes sort to the top and never enter the median
    # window.  N is a power of two here (128) so BLOCK == N and mask is all-true.
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # In-register bitonic sort (ascending), elementwise scatter only.
    # For each bitonic merge stage k (2,4,...,BLOCK) with half-size jk:
    #   compare-exchange pairs (i=m+t, j=m+t+jk);
    #   blocks [0,k/2) ascending, [k/2,k) descending; pairs with i>=k untouched.
    #   x[i] <- min/max, x[j] <- max/min, scattered via per-lane equality masks.
    for k in tl.static_range(2, BLOCK + 1, 2):
        half: tl.constexpr = k // 2
        for jk in tl.static_range(half, 0, -1):
            for m in tl.static_range(0, BLOCK, 2 * jk):
                t = tl.arange(0, jk)
                i = m + t
                j = m + t + jk
                inblk = i < k
                # gather the two operands of each pair via per-lane one-hot masks
                xi = tl.sum(tl.where(offs[:, None] == i[None, :], x[:, None], 0.0), 0)
                xj = tl.sum(tl.where(offs[:, None] == j[None, :], x[:, None], 0.0), 0)
                mn = tl.minimum(xi, xj)
                mx = tl.maximum(xi, xj)
                # block [0,k/2) ascending, [k/2,k) descending
                asc = (m // half) == 0
                vi = tl.where(asc, mn, mx)
                vj = tl.where(asc, mx, mn)
                # scatter results back (only where the lane index matches)
                x = tl.where(offs == i, vi, x)
                x = tl.where(offs == j, vj, x)

    # x is ascending now.  Median indices (0-based):
    #   even N -> (N//2 - 1, N//2) ;  odd N -> both (N-1)//2.
    lo_k = (N - 1) // 2
    hi_k = N // 2
    lo = tl.sum(tl.where(offs == lo_k, x, 0.0))
    hi = tl.sum(tl.where(offs == hi_k, x, 0.0))
    med = (lo + hi) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N=N, BLOCK=BLOCK)
        return out
