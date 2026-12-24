import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # Load the row, padded with +inf so padded lanes sort to the top and never
    # enter the median window.  N is a power of two here (128) so BLOCK == N.
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Median without a full sort.  For a power-of-two even N the median is the
    # average of the two center order statistics (0-based ranks N/2-1 and N/2).
    # For every candidate lane p compute its (tie-handled) ascending rank from
    # the counts of lanes smaller than / equal to x[p]; the lanes whose rank is
    # exactly N/2-1 and N/2 hold the two center values.  All ops are reductions
    # (tl.sum) or elementwise -- no gather, no cross-shape op, no tl.sort.
    #   rank(p) = #{q: x[q] < x[p]} + #{q: x[q] == x[p]} - 1   (ties are random)
    lt  = tl.sum(tl.where(x[:, None] <  x[None, :], 1.0, 0.0), 1)
    eq  = tl.sum(tl.where(x[:, None] == x[None, :], 1.0, 0.0), 1)
    rank = lt + eq - 1.0

    lo_k = (N - 1) // 2
    hi_k = N // 2
    # pick the lane whose rank equals the wanted order statistic
    lo = tl.sum(tl.where((rank == lo_k) & mask, x, 0.0))
    hi = tl.sum(tl.where((rank == hi_k) & mask, x, 0.0))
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
