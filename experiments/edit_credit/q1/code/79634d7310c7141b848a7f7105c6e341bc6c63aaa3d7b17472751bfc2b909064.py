import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    shift_amount,
    batch_size, input_channels, height, width,
    kernel_h, kernel_w,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M

    offs_m = m0 + tl.arange(0, BLOCK_M)
    mask_m = offs_m < (input_channels * height * width)

    c = offs_m // (height * width)
    rem = offs_m % (height * width)
    h = rem // width
    w = rem % width

    kh = offs_m // (input_channels * kernel_h * kernel_w)
    rem_k = offs_m % (input_channels * kernel_h * kernel_w)
    ki = rem_k // (kernel_h * kernel_w)
    rem_kw = rem_k % (kernel_h * kernel_w)
    ki_h = rem_kw // kernel_w
    ki_w = rem_kw % kernel_w

    # circular index after rolling by shift_amount along (h, w)
    src_h = (h + shift_amount) % height
    src_w = (w + shift_amount) % width

    ptr = x_ptr + c * height * width + src_h * width + src_w
    val = tl.load(ptr, mask=mask_m, other=0.0)

    out_ptrs = out_ptr + ki * height * width + (ki_h * kernel_w + ki_w) * batch_size + h * width + w
    tl.store(out_ptrs, val, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        shift = self.shift_amount
        out = torch.empty((B, C * kH * kW, H * W), dtype=x.dtype, device=x.device)

        BLOCK_M = 256
        M = C * H * W
        grid = (triton.cdiv(M, BLOCK_M),)
        _roll_unfold_kernel[grid](
            x, out,
            shift,
            B, C, H, W,
            kH, kW,
            BLOCK_M=BLOCK_M,
        )
        return out
