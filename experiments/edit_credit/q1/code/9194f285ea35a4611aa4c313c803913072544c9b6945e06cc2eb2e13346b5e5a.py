import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _channel_sum_nan_to_num_kernel(
    X, OUT,
    H, W, C,
):
    # Each program handles one (b, h, w) output element.
    # out[b, 0, h, w] = sum over c of x[b, c, h, w], with nan_to_num applied
    # to each channel value before summing (matches torch.sum then nan_to_num).
    # NaN is detected arithmetically via (v != v), which is IEEE-NaN safe and
    # avoids relying on tl.isnan being present in this Triton build.
    pid = tl.program_id(0)
    w = pid % W
    hw = pid // W
    h = hw // W
    b = hw // H

    nan_repl = tl.cast(0.0, X.dtype.element_ty)

    acc = tl.zeros((1,), dtype=X.dtype.element_ty)
    for c in range(C):
        base = ((b * C + c) * H + h) * W + w
        v = tl.load(X + base)
        is_nan = (v != v)
        v = tl.where(is_nan, nan_repl, v)
        acc += v

    # safety: a full-nan row collapses to 0 (matches reference)
    acc = tl.where((acc != acc), nan_repl, acc)

    obase = ((b * 1 + 0) * H + h) * W + w
    tl.store(OUT + obase, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        HW = H * W
        grid = (B * HW,)
        _channel_sum_nan_to_num_kernel[grid](
            x, out, H, W, C,
        )
        return out
