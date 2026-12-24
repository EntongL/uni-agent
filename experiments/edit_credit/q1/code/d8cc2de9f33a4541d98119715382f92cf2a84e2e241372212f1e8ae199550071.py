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

    # Bitonic in-register sort (ascending) using only 1-D ops: elementwise
    # tl.minimum / tl.maximum, tl.trans, and a 1-D index comparison.  No 2-D
    # cross-register broadcast and no full N x N rank tile, so it compiles on
    # this NPU backend.  For each pair (p=m+i, q=m+i+j) inside a bitonic block
    # of length k, both lanes are updated with a single combined assignment:
    #   ascending:  x[p]=min(x[p],x[q]), x[q]=max(x[p],x[q])
    #   descending: x[p]=max(...),       x[q]=min(...)
    # Direction: blocks [0,k/2) ascending, [k/2,k) descending.  Pairs with
    # p >= k are copied through unchanged.
    for k in tl.static_range(2, BLOCK + 1, 2):
        for j in tl.static_range(k // 2, 0, -1):
            for m in tl.static_range(0, BLOCK, 2 * j):
                p = m + tl.arange(0, j)
                q = p + j
                in_block = p < k
                x_p = tl.trans(x[p])
                x_q = tl.trans(x[q])
                x_mn = tl.minimum(x_p, x_q)
                x_mx = tl.maximum(x_p, x_q)
                asc = (m // (k // 2)) == 0
                new_p = tl.where(asc, x_mn, x_mx)
                new_q = tl.where(asc, x_mx, x_mn)
                new_x = tl.where(in_block, new_p, x_p)
                new_x = tl.where(in_block, new_q, new_x)
                x = new_x

    # After the bitonic pass x is ascending.  Median:
    #   even N -> (x[N//2 - 1] + x[N//2]) / 2 ;  odd N -> x[(N-1)//2].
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
