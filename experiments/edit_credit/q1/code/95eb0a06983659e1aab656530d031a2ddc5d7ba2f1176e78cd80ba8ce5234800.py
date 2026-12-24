import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_3d(
    x_ptr, w_ptr, cb_ptr, out_ptr,
    N, C, OC, H, W, KH, KW,
    pad_h, pad_w,
    negative_slope,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
):
    # 3D grid: (row_tiles, col_tiles, N * OC).
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    n_oc = tl.program_id(2)
    n = n_oc // OC
    oc = n_oc % OC

    conv_bias = tl.load(cb_ptr + oc).to(tl.float32)

    row = row_pid * TILE_R + tl.arange(0, TILE_R)
    col = col_pid * TILE_C + tl.arange(0, TILE_C)
    row_mask = row < H
    col_mask = col < W

    acc = tl.zeros((TILE_R, TILE_C), dtype=tl.float32)
    for ic in range(C):
        for kh in range(KH):
            ih = row - pad_h + kh
            ih_ok = (ih >= 0) & (ih < H) & row_mask
            for kw in range(KW):
                iw = col - pad_w + kw
                iw_ok = (iw >= 0) & (iw < W)
                ok = ih_ok[:, None] & iw_ok[None, :]
                xptr = x_ptr + (n * C + ic) * H * W + ih[:, None] * W + iw[None, :]
                xval = tl.load(xptr, mask=ok, other=0.0).to(tl.float32)
                wptr = w_ptr + (oc * C + ic) * KH * KW + kh * KW + kw
                wval = tl.load(wptr).to(tl.float32)
                acc += xval * wval

    acc += conv_bias
    acc = tl.where(acc > 0.0, acc, negative_slope * acc)

    optr = out_ptr + (n * OC + oc) * H * W
    omask = row_mask[:, None] & col_mask[None, :]
    tl.store(optr + row[:, None] * W + col[None, :], acc, mask=omask)


@triton.jit
def _pad_bias_kernel(
    out_ptr, bias_ptr,
    N, OC, H, W,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
):
    # 2D grid: (row_tiles, N * OC). Each program handles a (TILE_R x TILE_C)
    # block of output columns. Columns [0, W) read conv output + bias; the last
    # column (w == W) is the pad column: 0.0 + bias.
    row_pid = tl.program_id(0)
    n_oc = tl.program_id(1)
    oc = n_oc % OC

    bval = tl.load(bias_ptr + oc)

    row = row_pid * TILE_R + tl.arange(0, TILE_R)
    row_mask = row < H

    c0 = 0
    while c0 < W + 1:
        col = c0 + tl.arange(0, TILE_C)
        col_mask = col < W + 1
        ok = row_mask[:, None] & col_mask[None, :]

        conv_val = tl.load(out_ptr + n_oc * H * W + row[:, None] * W + col[None, :],
                           mask=ok & (col[None, :] < W), other=0.0)
        tl.store(out_ptr + n_oc * H * (W + 1) + row[:, None] * (W + 1) + col[None, :],
                 conv_val + bval, mask=ok)
        c0 += TILE_C


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        self.pad = nn.ConstantPad1d(padding=(0, 1), value=0.0)
        self.bias = nn.Parameter(torch.randn(bias_shape))

        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.KH, self.KW = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.KH = self.KW = int(kernel_size)
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        self.negative_slope = float(negative_slope)

    def forward(self, x):
        N, C, H, W = x.shape
        OC = self.out_channels
        W2 = W + 1

        weight = self.conv.weight
        conv_bias = self.conv.bias

        inter = torch.empty((N, OC, H, W), dtype=x.dtype, device=x.device)
        TILE_R = 32
        TILE_C = 64
        grid = (triton.cdiv(H, TILE_R), triton.cdiv(W, TILE_C), N * OC)
        _conv_leaky_3d[grid](
            x, weight, conv_bias, inter,
            N, C, OC, H, W, self.KH, self.KW,
            self.pad_h, self.pad_w,
            self.negative_slope,
            TILE_R=TILE_R, TILE_C=TILE_C,
            num_warps=8,
        )

        out = torch.empty((N, OC, H, W2), dtype=x.dtype, device=x.device)
        PTILE_R = 32
        PTILE_C = 128
        pgrid = (triton.cdiv(H, PTILE_R), N * OC)
        _pad_bias_kernel[pgrid](
            inter, self.bias, N, OC, H, W,
            TILE_R=PTILE_R, TILE_C=PTILE_C,
            num_warps=4,
        )
        return out
