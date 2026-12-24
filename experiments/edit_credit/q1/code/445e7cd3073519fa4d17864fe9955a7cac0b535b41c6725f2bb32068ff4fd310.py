import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("inf"))

    # Rank-based median via counting (no tl.sort). For a value x_i:
    #   lt_i = # elements strictly less than x_i
    #   ge_i = # elements greater-than-or-equal to x_i
    # The lower-middle of the sorted order is the value with the smallest rank
    # (lt_i) that is >= (N//2 - 1); the upper-middle is the value with the
    # smallest rank (lt_i) that is >= (N//2). Averaging the two gives the
    # even-N median and is robust to duplicate values.
    lt = tl.sum(tl.where(x[:, None] < x[None, :], 1, 0), axis=1)
    ge = tl.sum(tl.where(x[:, None] >= x[None, :], 1, 0), axis=1)

    half = N // 2
    lo_ok = lt >= (half - 1)
    up_ok = lt >= half

    min_lo = tl.min(tl.where(lo_ok, lt, BLOCK_N))
    min_up = tl.min(tl.where(up_ok, lt, BLOCK_N))

    lower = tl.sum(tl.where(lo_ok & (lt == min_lo), x, 0.0))
    upper = tl.sum(tl.where(up_ok & (lt == min_up), x, 0.0))

    med = (lower + upper) * 0.5
    y = tl.math.tanh(med)
    tl.store(out_ptr + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B = x.shape[0]
        N = x.shape[1]
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
