import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W, KH, KW,
    sH, sW,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    WOUT = H * W
    ckkw = KH * KW
    M = C * KH * KW * WOUT
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < M
    c = offs_m // (ckkw * WOUT)
    r1 = offs_m % (ckkw * WOUT)
    kh = r1 // (KW * WOUT)
    r2 = r1 % (KW * WOUT)
    kw = r2 // WOUT
    pos = r2 % WOUT
    ih = pos // W
    iw = pos % W
    src_h = (ih + kh - sH) % H
    src_w = (iw + kw - sW) % W
    src_off = ((b * C + c) * H + src_h) * W + src_w
    val = tl.load(x_ptr + src_off, mask=mask)
    tl.store(out_ptr + offs_m, val, mask=mask)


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
        KH, KW = self.kernel_size
        sH = self.shift_amount
        sW = self.shift_amount
        out = torch.empty((B, C * KH * KW, H * W), device=x.device, dtype=x.dtype)
        WOUT = H * W
        M = C * KH * KW * WOUT
        BLOCK_M = 128
        grid = (triton.cdiv(M, BLOCK_M), B)
        _roll_unfold_kernel[grid](
            x, out, B, C, H, W, KH, KW, sH, sW, BLOCK_M=BLOCK_M
        )
        return out
