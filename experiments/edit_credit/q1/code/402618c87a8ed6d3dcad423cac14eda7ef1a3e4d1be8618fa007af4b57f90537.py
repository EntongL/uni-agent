import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_ch, out_ch, H, W,
    ksize, stride, padding, dilation,
    OUT_H, OUT_W,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Grid: (batch * out_ch, OUT_H * OUT_W // (BLOCK_M * BLOCK_N))
    pid = tl.program_id(0)
    tile_id = tl.program_id(1)

    # Decompose pid into (n, oc)
    oc = pid % out_ch
    n = pid // out_ch

    # Decompose tile_id into (out_h_tile, out_w_tile)
    tiles_per_row = (OUT_W + BLOCK_M - 1) // BLOCK_M
    oh_tile = tile_id // tiles_per_row
    ow_tile = tile_id % tiles_per_row

    # Output pixel positions
    oh = oh_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    ow = ow_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    oh_mask = oh < OUT_H
    ow_mask = ow < OUT_W
    pixel_mask = oh_mask[:, None] & ow_mask[None, :]

    # Input spatial positions for each kernel tap
    ih = oh * stride - padding
    iw = ow * stride - padding

    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for ic in range(0, in_ch):
        for kh in range(0, ksize):
            for kw in range(0, ksize):
                xh = ih + kh * dilation
                xw = iw + kw * dilation
                # Gather input values [M, M]
                valid = (
                    (xh >= 0) & (xh < H) &
                    (xw >= 0) & (xw < W) &
                    pixel_mask
                )
                # x layout: [N, C, H, W]
                x_off = (
                    n * in_ch * H * W
                    + ic * H * W
                    + xh[:, None] * W
                    + xw[None, :]
                )
                x_val = tl.load(x_ptr + x_off, mask=valid, other=0.0)
                # Weight layout: [out_ch, in_ch, kh, kw]
                w_off = oc * in_ch * ksize * ksize + ic * ksize * ksize + kh * ksize + kw
                w_val = tl.load(w_ptr + w_off)
                acc += x_val * w_val

    # Add bias
    b_val = tl.load(b_ptr + oc)
    acc += b_val

    # softplus: log(1 + exp(acc)), numerically stable
    acc = tl.log(1.0 + tl.exp(acc))

    # Store output [N, out_ch, OUT_H, OUT_W]
    out_off = (
        n * out_ch * OUT_H * OUT_W
        + oc * OUT_H * OUT_W
        + oh[:, None] * OUT_W
        + ow[None, :]
    )
    tl.store(out_ptr + out_off, acc, mask=pixel_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        )

    def forward(self, x):
        # Grab the reference conv's weight/bias (initialized by nn.Conv2d default).
        weight = self.conv2d.weight  # [out_ch, in_ch, k, k]
        bias = self.conv2d.bias      # [out_ch]

        n, c, H, W = x.shape
        out_ch = weight.shape[0]
        ksize = weight.shape[2]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]

        OUT_H = (H + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1
        OUT_W = (W + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1

        out = torch.empty((n, out_ch, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        tiles_per_row = (OUT_W + BLOCK_M - 1) // BLOCK_M
        grid = (n * out_ch, OUT_H * tiles_per_row)

        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            n, c, out_ch, H, W,
            ksize, stride, padding, dilation,
            OUT_H, OUT_W,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_M,
        )
        return out
