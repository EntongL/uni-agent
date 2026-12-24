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
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh_tile = tl.program_id(2)
    ow_tile = tl.program_id(3)

    oh_start = oh_tile * BLOCK_OH
    ow_start = ow_tile * BLOCK_OW

    base = x_ptr + (b * num_channels + c) * in_h * in_w

    oh_off = tl.arange(0, BLOCK_OH)
    ow_off = tl.arange(0, BLOCK_OW)

    # For each output pixel (oh, ow), the input region is:
    #   rows: [oh_start + oh * sh, oh_start + oh * sh + kh)
    #   cols: [ow_start + ow * sw, ow_start + ow * sw + kw)
    # We compute the max over the kh x kw window.

    result = tl.full((BLOCK_OH, BLOCK_OW), float('-inf'), dtype=tl.float32)

    for i in range(kh):
        for j in range(kw):
            # Input row for output row oh: (oh_start + oh_off * sh) + i
            # Input col for output col ow: (ow_start + ow_off * sw) + j
            in_rows = oh_start + oh_off * sh + i
            in_cols = ow_start + ow_off * sw + j

            # Mask: output position must be valid
            out_row_valid = (oh_start + oh_off) < out_h
            out_col_valid = (ow_start + ow_off) < out_w
            mask = out_row_valid[:, None] & out_col_valid[None, :]

            val = tl.load(base + in_rows[:, None] * in_w + in_cols[None, :],
                          mask=mask, other=float('-inf'))
            result = tl.maximum(result, val)

    # LeakyReLU with default negative_slope=0.01
    result = tl.where(result > 0, result, 0.01 * result)

    # ELU with default alpha=1.0: x if x>0 else exp(x) - 1
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store
    out_base = out_ptr + (b * num_channels + c) * out_h * out_w
    out_rows = oh_start + oh_off
    out_cols = ow_start + ow_off
    out_mask = (oh_off < out_h - oh_start)[:, None] & (ow_off < out_w - ow_start)[None, :]
    tl.store(out_base + out_rows[:, None] * out_w + out_cols[None, :], result, mask=out_mask)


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
        # nn.MaxPool2d(kernel_size) defaults stride=kernel_size
        sh, sw = kh, kw
        out_h = (in_h - kh) // sh + 1
        out_w = (in_w - kw) // sw + 1

        out = torch.empty((num_batches, num_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_OH = 16
        BLOCK_OW = 16

        grid = (
            num_batches,
            num_channels,
            triton.cdiv(out_h, BLOCK_OH),
            triton.cdiv(out_w, BLOCK_OW),
        )

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_batches, num_channels, in_h, in_w, out_h, out_w,
            kh=kh, kw=kw,
            sh=sh, sw=sw,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )

        return out
