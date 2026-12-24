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
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_hw = pid_h * HW + pid_w
    x_base = x_ptr + b * C * HW

    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c in range(C):
        ptrs = x_base + c * HW + offs_hw
        vals = tl.load(ptrs, mask=(offs_hw < HW), other=0.0)
        # Robust, API-independent non-finite handling:
        #   x != x        -> NaN
        #   x * 0.0       -> NaN for both NaN and +/-inf
        #   (x > 0) - (x < 0) -> sign, +1 for +inf, -1 for -inf
        sign = (vals > 0.0) - (vals < 0.0)
        is_nonfinite = vals * 0.0 != 0.0
        vals = tl.where(is_nonfinite, sign * 3.4028234663852886e38, vals)
        acc += vals

    # acc is a finite sum of finite values; guard defensively for NaN.
    acc = tl.where(acc != acc, 0.0, acc)

    out_ptrs = out_ptr + b * HW + offs_hw
    tl.store(out_ptrs, acc, mask=(offs_hw < HW))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_HW = 256
        grid = (B, triton.cdiv(H, BLOCK_HW), triton.cdiv(W, BLOCK_HW))
        _sum_nan_to_num_kernel[grid](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
