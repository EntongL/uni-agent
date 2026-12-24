import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # Finite extreme (never -inf): a masked tail element must be smaller than
    # every real element so it is never counted as "less than" any real value,
    # yet finite so it cannot corrupt a tl.sum/tl.max reduce on this backend.
    NEG = -1e30

    # One program per row.  The whole row is a 1-D tile (N is a power of two
    # for the given shapes).  For each tile element x_t its rank among the row
    # is  rank(x_t) = sum_j (x_t < x_j).  (x_t < x_j) is a plain scalar-vs-tile
    # comparison (x_t a scalar loop value, x_j a tile element), so it never
    # forms a 2-D block, and the masked tail (x_j = NEG) is never counted.
    # With distinct values (the inputs are Gaussian) every element has a unique
    # rank in [0, N-1].  Only tl.sum is used for reduction.
    x = tl.load(X + base + offs, mask=mask, other=NEG)

    K = N // 2
    r_target = (N - 1) // 2          # rank of the lower central element

    # x_lo = the element whose rank equals r_target (the lower central value).
    x_lo = NEG
    for t in range(0, BLOCK_SIZE):
        xt = tl.sum(tl.where(offs == t, x, 0.0))           # scalar tile value
        lt = tl.sum((xt < x).to(tl.float32))               # rank of x_t
        x_lo = tl.sum(tl.where(lt == r_target, xt, NEG))   # keep the match

    # torch.median(x, dim=1)[0] is the N//2-th order statistic (0-indexed):
    #   even N -> mean of the two central values,  odd N -> the middle value.
    # The rank-r_target element is the lower central value; for even N the
    # upper central value has rank r_target + 1.
    if N % 2 == 0:
        x_hi = NEG
        for t in range(0, BLOCK_SIZE):
            xt = tl.sum(tl.where(offs == t, x, 0.0))
            lt = tl.sum((xt < x).to(tl.float32))
            x_hi = tl.sum(tl.where(lt == r_target + 1, xt, NEG))
        median = (x_lo + x_hi) * 0.5
    else:
        median = x_lo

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
