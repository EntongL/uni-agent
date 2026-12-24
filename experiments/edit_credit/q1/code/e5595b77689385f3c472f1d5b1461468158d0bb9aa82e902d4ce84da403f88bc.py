import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)

    # Even N: torch.median = average of the (N//2)-th smallest (0-based rank
    # N//2 - 1) and the (N//2)-th largest (0-based rank N//2).
    # Odd N: both collapse to the single middle element (rank N//2).
    r_lo = N // 2 - 1
    r_hi = N // 2

    lo = tl.min(x, axis=0)
    hi = tl.max(x, axis=0)

    le = (x <= hi).to(tl.int32)   # x <= max  -> block vs scalar
    lt = (x < lo).to(tl.int32)    # x <  min  -> block vs scalar

    # 0-based ascending rank of element i = (# strictly less) = cumsum(lt)-lt[i].
    asc = tl.cumsum(lt, axis=0) - lt
    # 0-based descending rank of element i = (# strictly greater) = cumsum(le)-le[i].
    desc = tl.cumsum(le, axis=0) - le

    lo_sel = (asc == r_lo).to(tl.float32)
    hi_sel = (desc == r_hi).to(tl.float32)
    lo_val = tl.sum(lo_sel * x, axis=0)
    hi_val = tl.sum(hi_sel * x, axis=0)
    median = (lo_val + hi_val) * 0.5

    # Stable tanh: tanh(x) = sign(x) * (1 - 2 / (e^{2|x|} + 1)).
    # Using |x| keeps e^{2|x|} >= 1 (no underflow) and avoids the e^{2x}
    # overflow that would NaN large-magnitude inputs.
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
