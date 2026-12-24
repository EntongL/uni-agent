import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    # Phase 1: mean of x over all n elements (unrolled in tiles, fixed grid of 1).
    sum_x = tl.zeros((), dtype=tl.float64)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
        sum_x += tl.sum(x)
    mean = sum_x / n

    # Phase 2: mean of squared deviations -> population variance (torch.std default).
    sum_sq = tl.zeros((), dtype=tl.float64)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
        d = x - mean
        sum_sq += tl.sum(d * d)
    var = sum_sq / n
    std = tl.sqrt(var)

    # torch.all(std) on a 0-dim tensor returns the scalar itself as a bool.
    # std is always non-negative, so the reduction is True unless it is NaN.
    val = std.to(tl.float32)
    res = (val == val) & (val != 0.0)
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        out = torch.empty((), dtype=torch.bool, device=x.device)
        _std_all_kernel[(1,)](x, out, n, BLOCK_SIZE=1024, num_warps=4)
        return out
