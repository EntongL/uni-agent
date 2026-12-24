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
    out_h, out_w,
    KW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # grid: (B * C * out_h, cdiv(out_w, BLOCK_N))
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    pid_h = pid_bh % out_h
    pid_c = (pid_bh // out_h) % input_channels
    pid_b = pid_bh // (out_h * input_channels)

    # patch start (stride 3)
    start_h = pid_h * 3
    offs_n = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < out_w
    start_w = offs_n * 3

    koffs = tl.arange(0, KW)
    mask_k = koffs < (kernel_h * kernel_w)
    kh = koffs // kernel_w
    kw = koffs % kernel_w

    # source = rolled window  (start + kh + shift) % N   -> [N, 1, KW]
    sh = (start_h + kh + shift_amount) % height
    sw = (start_w[:, None] + kw[None, :] + shift_amount) % width
    src = (pid_b * input_channels + pid_c) * height * width + sh * width + sw
    src3 = src[:, None, :]
    mask2d = (mask_n[:, None] & mask_k[None, :])[:, None, :]
    vals = tl.load(x_ptr + src3, mask=mask2d, other=0.0)   # [N, 1, KW]

    # out[b, c*KW + k, h*W + w] = vals[h, w, k]
    out_base = out_ptr + (pid_b * input_channels + pid_c) * (kernel_h * kernel_w) \
        * out_h * out_w + pid_h * out_w
    out_ptrs = out_base + koffs[None, :, None] * (out_h * out_w) \
        + offs_n[:, None, None]
    out_mask = mask_n[:, None, None] & mask_k[None, :, None]
    tl.store(out_ptrs, vals, mask=out_mask)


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
        # strided (stride 3) im2col with padded output extent (ceil(N/3))
        out_h = (H + 3 - 1) // 3
        out_w = (W + 3 - 1) // 3
        out = torch.empty((B, C * kH * kW, out_h * out_w), dtype=x.dtype, device=x.device)

        BLOCK_N = 16
        grid = (B * C * out_h, triton.cdiv(out_w, BLOCK_N))
        _roll_unfold_kernel[grid](
            x, out,
            shift,
            B, C, H, W,
            kH, kW,
            out_h, out_w,
            KW=kH * kW,
            BLOCK_N=BLOCK_N,
        )
        return out
