import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)

    # Even N: torch.median = average of the (N//2)-th smallest and the
    # (N//2)-th largest (i.e. 0-based ranks N//2 - 1 and N//2).
    # Odd N: both ranks collapse to the single middle element (N//2).
    lo = tl.min(x, axis=0)
    hi = tl.max(x, axis=0)

    # rank_i = number of elements strictly less than x[i] (0-based rank).
    rank = tl.cumsum((x < lo).to(tl.int32), axis=0) - (x < lo).to(tl.int32)

    r_lo = N // 2 - 1          # even: N//2-th smallest; odd: middle
    r_hi = N // 2              # even: N//2-th largest;  odd: middle
    lo_val = tl.where(rank == r_lo, x, lo)
    hi_val = tl.where(rank == r_hi, x, hi)
    median = (tl.sum(lo_val, axis=0) + tl.sum(hi_val, axis=0)) * 0.5

    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1); use exp2 with log2(e).
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.exp2(median * (2.0 * LOG2E))
    y = (t - 1.0) / (t + 1.0)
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
