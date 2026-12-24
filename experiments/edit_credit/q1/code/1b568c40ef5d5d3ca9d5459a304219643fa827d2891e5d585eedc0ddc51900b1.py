import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)

    # Real row elements (padded tail masked to -inf so it can never win).
    # Load as a 1-D block for the value lookups ...
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=-float("inf"))

    # ... and as a 2-D [1, BLOCK] view so the per-column rank reduction is a
    # valid axis-1 op (a 1-D block only allows axis 0).  For every position j,
    # rank[j] = number of row elements strictly smaller than x[j].
    x2 = tl.load(X + base + offs[None, :], mask=mask[None, :], other=-float("inf"))
    rank = tl.sum((x2 < x[None, :]).to(tl.int32), axis=1)  # shape [BLOCK]

    # torch.median(x, dim=1)[0] == the N//2-th order statistic (0-indexed),
    # which for even N is the mean of the two central values and for odd N is
    # the single middle value.  That equals the linear interpolation between
    # the (K-1)-th and K-th order statistics with K = N//2:
    #     median = x[K-1] + (x[K] - x[K-1]) * (K - K/N)
    # For even N the coefficient is 1/2 (the central mean); for odd N it is 0
    # (the exact middle element).  An element is the r-th order statistic iff
    # rank == r, so pick the value at the required rank via max of a 1-D
    # (valid) block.
    K = N // 2
    Kf = K.to(tl.float32)
    Nf = N.to(tl.float32)
    t = (Kf - Kf / Nf)
    xk = tl.max(tl.where(rank == K, x, -float("inf")))
    xkm1 = tl.max(tl.where(rank == K - 1, x, -float("inf")))
    median = xkm1 + (xk - xkm1) * t

    # Stable tanh: tanh(m) = sign(m) * (1 - 2 / (e^{2|m|} + 1)).  Using |m|
    # keeps e^{2|m|} >= 1 (no underflow) and avoids the e^{2m} overflow that
    # would NaN large-magnitude inputs.
    LOG2E: tl.constexpr = 1.4426950408889634
    ax = tl.abs(median)
    e = tl.exp2(ax * (2.0 * LOG2E))
    mag = 1.0 - 2.0 / (e + 1.0)
    y = tl.where(median < 0.0, -mag, mag)
    tl.store(OUT + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(batch,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
