import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))
    # Padding lanes hold +inf so they sort to the top and never affect the median.

    # Full-row transposed matrix so any lane can be gathered with a 1-D index:
    #   R[i, 0] == x[i].  (BLOCK, BLOCK) = 196608 bits, fits the buffer.
    R = tl.trans(x[:, None])

    # Standard bitonic in-register sort (ascending).  For each compare-exchange
    # pair (i = m+t, j = m+t+jk) inside a bitonic block of length k:
    #   ascending:  x[i]=min(x_i,x_j), x[j]=max(x_i,x_j)
    #   descending: x[i]=max(...),     x[j]=min(...)
    # Direction: blocks [0,k/2) ascending, [k/2,k) descending.  Pairs with
    # i >= k are left unchanged.
    for k in tl.static_range(2, BLOCK + 1, 2):
        for jk in tl.static_range(k // 2, 0, -1):
            for m in tl.static_range(0, BLOCK, 2 * jk):
                t = tl.arange(0, jk)
                i = m + t
                j = m + t + jk
                xi = R[i, 0]
                xj = R[j, 0]
                mn = tl.minimum(xi, xj)
                mx = tl.maximum(xi, xj)
                asc = (m // (k // 2)) == 0
                vi = tl.where(asc, mn, mx)
                vj = tl.where(asc, mx, mn)
                # scatter x[i] <- vi (only for i < k), x[j] <- vj (only for j < k)
                R = tl.where(i[:, None] == offs[None, :], vi[:, None], R)
                R = tl.where((i < k)[:, None] == offs[None, :], vi[:, None], R)
                R = tl.where(j[:, None] == offs[None, :], vj[:, None], R)
                R = tl.where((j < k)[:, None] == offs[None, :], vj[:, None], R)

    # After the bitonic pass x is ascending.  Median:
    #   even N -> (x[N//2 - 1] + x[N//2]) / 2 ;  odd N -> x[(N-1)//2].
    lo_k = (N - 1) // 2
    hi_k = N // 2
    lo = tl.sum(tl.where(offs == lo_k, R[offs, 0], 0.0))
    hi = tl.sum(tl.where(offs == hi_k, R[offs, 0], 0.0))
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
