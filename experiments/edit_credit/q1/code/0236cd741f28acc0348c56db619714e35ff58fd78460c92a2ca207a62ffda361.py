import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)
    lo = tl.min(x, axis=0)
    hi = tl.max(x, axis=0)
    # torch.median with even N returns the average of the two central values:
    # lower = (N // 2)-th smallest, upper = (N // 2)-th largest.
    ge_lo = (x >= lo).to(tl.int32)
    ge_hi = (x >= hi).to(tl.int32)
    rank_lo = tl.cumsum(ge_lo, axis=0) - ge_lo  # 0-based rank of each element
    rank_hi = N - tl.cumsum(ge_hi, axis=0)      # 0-based rank of each element
    lower = tl.where(rank_lo == (N // 2), x, lo)
    upper = tl.where(rank_hi == (N // 2), x, hi)
    median = (lower + upper) * 0.5
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1); use exp2 with log2(e) for precision.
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
