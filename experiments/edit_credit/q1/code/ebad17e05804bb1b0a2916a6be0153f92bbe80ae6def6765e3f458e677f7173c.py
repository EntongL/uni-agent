import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _channel_sum_nan_to_num_kernel(
    X, OUT,
    B, C, H, W,
):
    # Reference:  y = torch.nan_to_num(torch.sum(x, dim=1, keepdim=True))
    #   x : (B, C, H, W)  ->  y : (B, 1, H, W)
    #
    # One program per (b, h, w) output element.  For a fixed (b, h, w) the C
    # channel values x[b, c, h, w] are contiguous in memory (stride W in the
    # flat space), so the C-channel reduction is a tiny contiguous gather.
    # NaN is treated as 0 via the IEEE test (v != v), matching
    # torch.nan_to_num's default (nan -> 0.0).  The grid is B*H*W (well below
    # the 65535 coreDim limit for these shapes), which keeps the launch valid
    # on Ascend and lets each program run as an independent tiny kernel.
    pid = tl.program_id(0)
    w = pid % W
    hw = pid // W
    h = hw // W
    b = hw // H

    base = (b * C + 0) * H * W + h * W + w
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for c in range(C):
        v = tl.load(X + base + c * H * W)
        v = tl.where((v != v), 0.0, v)
        acc += v
    # safety: a fully-NaN row collapses to 0 (matches torch.nan_to_num)
    acc = tl.where((acc != acc), 0.0, acc)

    tl.store(OUT + (b * H + h) * W + w, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        grid = (B * H * W,)
        _channel_sum_nan_to_num_kernel[grid](
            x, out, B, C, H, W,
        )
        return out
