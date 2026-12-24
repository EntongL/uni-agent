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
    # 1-D grid over (batch * out_ch * n_tiles); each program loops its
    # assigned tiles so the grid dim stays <= 65535.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    n_tiles = tl.cdiv(OUT_H, BLOCK_M) * tl.cdiv(OUT_W, BLOCK_M)
    total = batch_size * out_ch * n_tiles

    for base in range(pid, total, nprog):
        tile = base % n_tiles
        no = base // n_tiles
        oc = no % out_ch
        n = no // out_ch

        tiles_per_row = tl.cdiv(OUT_W, BLOCK_M)
        oh_tile = tile // tiles_per_row
        ow_tile = tile % tiles_per_row

        oh = oh_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        ow = ow_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        oh_mask = oh < OUT_H
        ow_mask = ow < OUT_W
        pixel_mask = oh_mask[:, None] & ow_mask[None, :]

        ih = oh * stride - padding
        iw = ow * stride - padding

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

        for ic in range(0, in_ch):
            for kh in range(0, ksize):
                for kw in range(0, ksize):
                    xh = ih + kh * dilation
                    xw = iw + kw * dilation
                    valid = (
                        (xh >= 0) & (xh < H) &
                        (xw >= 0) & (xw < W) &
                        pixel_mask
                    )
                    x_off = (
                        n * in_ch * H * W
                        + ic * H * W
                        + xh[:, None] * W
                        + xw[None, :]
                    )
                    x_val = tl.load(x_ptr + x_off, mask=valid, other=0.0)
                    w_off = oc * in_ch * ksize * ksize + ic * ksize * ksize + kh * ksize + kw
                    w_val = tl.load(w_ptr + w_off)
                    acc += x_val * w_val

        b_val = tl.load(b_ptr + oc)
        acc += b_val
        acc = tl.log(1.0 + tl.exp(acc))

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
        n_tiles = ((OUT_H + BLOCK_M - 1) // BLOCK_M) * ((OUT_W + BLOCK_M - 1) // BLOCK_M)
        grid = (256,)

        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            n, c, out_ch, H, W,
            ksize, stride, padding, dilation,
            OUT_H, OUT_W,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_M,
        )
        return out
