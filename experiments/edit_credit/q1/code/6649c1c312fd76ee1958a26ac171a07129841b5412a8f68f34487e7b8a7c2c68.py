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
    KW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # grid: (B * C * height, cdiv(width, BLOCK_N)); one (h) row of output per program.
    # out[b, c*KW + k, h*width + w] = x[b, c, (h+shift)%H, (w+shift)%W]   (center at h,w)
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    pid_h = pid_bh % height
    pid_c = (pid_bh // height) % input_channels
    pid_b = pid_bh // (height * input_channels)

    offs_n = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < width

    sh = (pid_h + shift_amount) % height
    sw = (offs_n + shift_amount) % width
    src = (pid_b * input_channels + pid_c) * height * width + sh * width + sw
    vals = tl.load(x_ptr + src, mask=mask_n, other=0.0)   # [N]

    koffs = tl.arange(0, KW)
    mask_k = koffs < (kernel_h * kernel_w)
    mask2d = mask_k[:, None] & mask_n[None, :]

    out_base = out_ptr + (pid_b * input_channels + pid_c) * (kernel_h * kernel_w) \
        * height * width + pid_h * width
    out_ptrs = out_base + koffs[:, None] * (height * width) + offs_n[None, :]
    tl.store(out_ptrs, vals[None, :], mask=mask2d)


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
        # spatial extent equals full input (H x W) -> numel B * C*KW * H*W
        out = torch.empty((B, C * kH * kW, H * W), dtype=x.dtype, device=x.device)

        BLOCK_N = 64
        grid = (B * C * H, triton.cdiv(W, BLOCK_N))
        _roll_unfold_kernel[grid](
            x, out,
            shift,
            B, C, H, W,
            kH, kW,
            KW=kH * kW,
            BLOCK_N=BLOCK_N,
        )
        return out
