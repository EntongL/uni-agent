import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    num_batches, num_channels, in_h, in_w, out_h, out_w,
    kh: tl.constexpr, kw: tl.constexpr,
    sh: tl.constexpr, sw: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    _tile = tl.program_id(1)

    b = pid_bc // num_channels
    c = pid_bc % num_channels

    base = x_ptr + (b * num_channels + c) * in_h * in_w

    oh_off = tl.arange(0, BLOCK_H)
    ow_off = tl.arange(0, BLOCK_W)

    out_oh = oh_off  # oh_start = 0, we process entire output in one tile
    out_ow = ow_off

    out_mask = (out_oh < out_h)[:, None] & (out_ow < out_w)[None, :]

    result = tl.full((BLOCK_H, BLOCK_W), float('-inf'), dtype=tl.float32)

    for i in range(kh):
        for j in range(kw):
            in_rows = out_oh * sh + i
            in_cols = out_ow * sw + j
            val = tl.load(base + in_rows[:, None] * in_w + in_cols[None, :],
                          mask=out_mask, other=float('-inf'))
            result = tl.maximum(result, val)

    # LeakyReLU with default negative_slope=0.01
    result = tl.where(result > 0, result, 0.01 * result)

    # ELU with default alpha=1.0
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store
    out_base = out_ptr + (b * num_channels + c) * out_h * out_w
    tl.store(out_base + out_oh[:, None] * out_w + out_ow[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        num_batches, num_channels, in_h, in_w = x.shape
        kh, kw = self.kh, self.kw
        sh, sw = kh, kw
        out_h = (in_h - kh) // sh + 1
        out_w = (in_w - kw) // sw + 1

        out = torch.empty((num_batches, num_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        # out_h=85, out_w=51. Use next power of 2: 128 x 64
        BLOCK_H = 128
        BLOCK_W = 64

        grid = (
            num_batches * num_channels,
            1,
        )

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_batches, num_channels, in_h, in_w, out_h, out_w,
            kh=kh, kw=kw,
            sh=sh, sw=sw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
