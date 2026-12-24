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
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        vals = tl.where(tl.isposinf(vals), 3.4028234663852886e38, vals)
        vals = tl.where(tl.isneginf(vals), -3.4028234663852886e38, vals)
        acc += vals

    acc = tl.where(tl.isnan(acc), 0.0, acc)
    acc = tl.where(tl.isposinf(acc), 3.4028234663852886e38, acc)
    acc = tl.where(tl.isneginf(acc), -3.4028234663852886e38, acc)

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
