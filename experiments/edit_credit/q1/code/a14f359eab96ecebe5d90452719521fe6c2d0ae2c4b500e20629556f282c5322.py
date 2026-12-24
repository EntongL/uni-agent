import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_kernel(
    x_ptr, w_ptr, cb_ptr, out_ptr,
    N, C, OC, H, W, KH, KW,
    pad_h, pad_w,
    negative_slope,
    TILE: tl.constexpr,
):
    # Program grid: (N * OC). Each program computes one (n, oc) over all H rows,
    # processing rows in tiles of TILE.
    pid = tl.program_id(0)
    n = pid // OC
    oc = pid % OC

    conv_bias = tl.load(cb_ptr + oc).to(tl.float32)

    row0 = 0
    while row0 < H:
        row = row0 + tl.arange(0, TILE)
        row_mask = row < H

        acc = tl.zeros((TILE, W), dtype=tl.float32)
        for ic in range(C):
            for kh in range(KH):
                ih = row - pad_h + kh
                ih_ok = (ih >= 0) & (ih < H) & row_mask
                for kw in range(KW):
                    iw = tl.arange(0, W)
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
        ow = tl.arange(0, W)
        omask = row_mask[:, None] & (ow < W)[None, :]
        tl.store(optr + row[:, None] * W + ow[None, :], acc, mask=omask)

        row0 += TILE


@triton.jit
def _pad_bias_kernel(
    out_ptr, bias_ptr,
    N, OC, H, W,
    TILE: tl.constexpr,
):
    # out[n, oc, h, w]  for w in [0, W):  out = conv_leaky[n,oc,h,w] + bias[oc]
    # out[n, oc, h, W]  (new last column, pad value 0.0) : out = 0.0 + bias[oc]
    # Resulting last column is constant across h and equals bias[oc].
    pid = tl.program_id(0)
    total = N * OC * H
    rows_per = tl.num_programs(0)

    start = pid * TILE
    stride = rows_per * TILE
    idx = start
    while idx < total:
        r = idx + tl.arange(0, TILE)
        rmask = r < total
        n = r // (OC * H)
        rem = r % (OC * H)
        oc = rem // H
        h = rem % H
        w = tl.arange(0, W + 1)
        wmask = w < W + 1
        ok = rmask[:, None] & wmask[None, :]

        conv_val = tl.load(out_ptr + r[:, None] * W + w[None, :],
                           mask=ok & (w[None, :] < W), other=0.0)
        bval = tl.load(bias_ptr + oc)
        tl.store(out_ptr + r[:, None] * (W + 1) + w[None, :],
                 conv_val + bval, mask=ok)
        idx += stride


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

        # Intermediate: conv + leaky, shape (N, OC, H, W)
        inter = torch.empty((N, OC, H, W), dtype=x.dtype, device=x.device)
        TILE = 32
        grid = (N * OC,)
        _conv_leaky_kernel[grid](
            x, weight, conv_bias, inter,
            N, C, OC, H, W, self.KH, self.KW,
            self.pad_h, self.pad_w,
            self.negative_slope,
            TILE=TILE,
            num_warps=8,
        )

        # Final: pad to W2 and add bias, shape (N, OC, H, W2)
        out = torch.empty((N, OC, H, W2), dtype=x.dtype, device=x.device)
        _pad_bias_kernel[(256,)](
            inter, self.bias, N, OC, H, W,
            TILE=64,
            num_warps=4,
        )
        return out
