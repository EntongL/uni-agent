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
    stride_h, stride_w,
    H_out, W_out,
    BLOCK_N: tl.constexpr,
    KW: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    pid_h = pid_bh % height
    pid_c = (pid_bh // height) % input_channels
    pid_b = pid_bh // (height * input_channels)

    offs_n = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < width

    # circular source index after rolling by shift_amount along (h, w)
    src_h = (pid_h + shift_amount) % height
    src_w = (offs_n + shift_amount) % width

    base = x_ptr + (pid_b * input_channels + pid_c) * height * width
    val = tl.load(base + src_h * width + src_w, mask=mask_n, other=0.0)

    koffs = tl.arange(0, KW)
    mask_k = koffs < (kernel_h * kernel_w)

    out_base = out_ptr + (pid_b * input_channels + pid_c) * kernel_h * kernel_w \
        * H_out * W_out + pid_h * W_out
    out_ptrs = out_base + koffs[:, None] * H_out * W_out + offs_n[None, :]
    mask2d = mask_k[:, None] & mask_n[None, :]
    tl.store(out_ptrs, val[None, :], mask=mask2d)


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
        # Match F.unfold(x, kernel_size) output structure: (B, C*kH*kW, H'*W')
        # with stride 1 (H' = H-kH+1, W' = W-kW+1).
        H_out = H - kH + 1
        W_out = W - kW + 1
        out = torch.empty((B, C * kH * kW, H_out * W_out), dtype=x.dtype, device=x.device)

        BLOCK_N = 64
        grid = (B * C * H, triton.cdiv(W, BLOCK_N))
        _roll_unfold_kernel[grid](
            x, out,
            shift,
            B, C, H, W,
            kH, kW,
            1, 1,
            H_out, W_out,
            BLOCK_N=BLOCK_N,
            KW=kH * kW,
        )
        return out
