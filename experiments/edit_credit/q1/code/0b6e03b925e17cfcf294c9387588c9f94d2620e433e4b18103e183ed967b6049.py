import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(
    x_ptr, out_ptr,
    C, HW,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW
    x_base = x_ptr + b * C * HW

    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c in range(C):
        ptrs = x_base + c * HW + hw
        vals = tl.load(ptrs)
        # Robust, API-independent non-finite handling:
        #   x * 0.0       -> NaN for both NaN and +/-inf
        #   (x > 0) - (x < 0) -> sign, +1 for +inf, -1 for -inf
        sign = (vals > 0.0) - (vals < 0.0)
        is_nonfinite = vals * 0.0 != 0.0
        vals = tl.where(is_nonfinite, sign * 3.4028234663852886e38, vals)
        acc += vals

    # acc is a finite sum of finite values; guard defensively for NaN.
    acc = tl.where(acc != acc, 0.0, acc)

    out_ptrs = out_ptr + b * HW + hw
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_HW = 256
        _sum_nan_to_num_kernel[(B * HW,)](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
