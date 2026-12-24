import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   height, width,
                                   kh, kw, sh, sw,
                                   out_h, out_w,
                                   BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    plane = tl.program_id(0)
    tile_id = tl.program_id(1)

    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    tile_h = tile_id // num_w_blocks
    tile_w = tile_id % num_w_blocks

    oh_start = tile_h * BLOCK_H
    ow_start = tile_w * BLOCK_W

    oh = oh_start + tl.arange(0, BLOCK_H)
    ow = ow_start + tl.arange(0, BLOCK_W)

    oh_mask = oh < out_h
    ow_mask = ow < out_w
    out_mask = oh_mask[:, None] & ow_mask[None, :]

    result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)

    for i in range(0, kh):
        for j in range(0, kw):
            ih = oh * sh + i
            iw = ow * sw + j
            idx = ih[:, None] * width + iw[None, :]
            vals = tl.load(x_ptr + plane * height * width + idx, mask=out_mask, other=float('-inf'))
            result = tl.maximum(result, vals)

    # LeakyReLU with default negative_slope=0.01
    result = tl.where(result > 0, result, 0.01 * result)
    # ELU with default alpha=1.0
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    out_idx = oh[:, None] * out_w + ow[None, :]
    tl.store(out_ptr + plane * out_h * out_w + out_idx, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kh, self.kw
        # nn.MaxPool2d default stride = kernel_size
        sh, sw = kh, kw
        out_h = (height - kh) // sh + 1
        out_w = (width - kw) // sw + 1

        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        num_h_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        num_w_blocks = (out_w + BLOCK_W - 1) // BLOCK_W

        grid = (batch_size * in_channels, num_h_blocks * num_w_blocks)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            height, width,
            kh, kw, sh, sw,
            out_h, out_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
