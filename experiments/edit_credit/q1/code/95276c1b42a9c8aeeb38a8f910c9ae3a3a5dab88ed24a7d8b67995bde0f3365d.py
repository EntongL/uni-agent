import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, Cin, Cout, Hin, Win,
    Kh, Kw, Sh, Sw, Ph, Pw, OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # One program computes a (BLOCK_H x BLOCK_W) tile of a single (batch, channel)
    # slice of the transposed-convolution output.
    pid = tl.program_id(0)
    per_channel = OH * OW
    c = pid // per_channel
    rem = pid % per_channel
    bh = rem // OW
    bw = rem % OW
    b = bh // OH
    h0 = bh % OH
    w0 = bw

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    valid = (oh < OH) & (ow < OW)
    offs2d = oh[:, None] * OW + ow[None, :]
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for i in range(0, Cin):
        for kh in range(0, Kh):
            for kw in range(0, Kw):
                # input index corresponding to output pixel (oh, ow)
                ih = (oh - Ph) // Sh + kh
                iw = (ow - Pw) // Sw + kw
                # 2D masks (valid is 2D)
                ihm = (ih[:, None] >= 0) & (ih[:, None] < Hin) & valid
                iwm = (iw[None, :] >= 0) & (iw[None, :] < Win) & valid
                x = tl.load(
                    x_ptr + b * Cin * Hin * Win + i * Hin * Win + ih[:, None] * Win + iw[None, :],
                    mask=ihm & iwm, other=0.0,
                )
                w = tl.load(
                    w_ptr + c * Cin * Kh * Kw + i * Kh * Kw + kh * Kw + kw,
                )
                acc += x * w

    bias = tl.load(b_ptr + c)
    acc = acc + bias
    tl.store(
        out_ptr + (b * Cout + c) * OH * OW + offs2d,
        acc.to(out_ptr.dtype.element_ty),
        mask=valid,
    )


@triton.jit
def _bilinear_upsample_kernel(
    in_ptr, out_ptr,
    Cin, H, W,  # input spatial size
    SH, SW,     # output spatial size (== H*scale, W*scale)
    BLOCK: tl.constexpr,
):
    # Elementwise bilinear upsampling. Each program handles a block of output
    # pixels (channel, h, w); a fixed grid of 256 programs loops tiles.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = Cin * SH * SW
    for start in range(pid * BLOCK, total, npg * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        w = idx % SW
        hw = idx // SW
        h = hw % SH
        c = hw // SH

        # source coordinate in input space (continuous)
        fx = (h.to(tl.float32) - 0.5) * 2.0 + 0.5
        fy = (w.to(tl.float32) - 0.5) * 2.0 + 0.5
        x0 = fx.to(tl.int32)
        y0 = fy.to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        x0c = tl.minimum(x0, H - 1)
        x1c = tl.minimum(x1, H - 1)
        y0c = tl.minimum(y0, W - 1)
        y1c = tl.minimum(y1, W - 1)
        wx = fx - x0.to(tl.float32)
        wy = fy - y0.to(tl.float32)

        base = c * H * W
        v00 = tl.load(in_ptr + base + x0c * W + y0c, mask=mask, other=0.0)
        v01 = tl.load(in_ptr + base + x0c * W + y1c, mask=mask, other=0.0)
        v10 = tl.load(in_ptr + base + x1c * W + y0c, mask=mask, other=0.0)
        v11 = tl.load(in_ptr + base + x1c * W + y1c, mask=mask, other=0.0)

        top = v00 * (1.0 - wy) + v01 * wy
        bot = v10 * (1.0 - wy) + v11 * wy
        val = top * (1.0 - wx) + bot * wx
        tl.store(out_ptr + idx, val.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, scale_factor, mode):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.Kh, self.Kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.Kh = self.Kw = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.Sh, self.Sw = int(stride[0]), int(stride[1])
        else:
            self.Sh = self.Sw = int(stride)
        if isinstance(padding, (tuple, list)):
            self.Ph, self.Pw = int(padding[0]), int(padding[1])
        else:
            self.Ph = self.Pw = int(padding)
        if isinstance(output_padding, (tuple, list)):
            self.OPh, self.OPw = int(output_padding[0]), int(output_padding[1])
        else:
            self.OPh = self.OPw = int(output_padding)
        self.scale_factor = float(scale_factor)
        self.mode = mode
        self._conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )

    def forward(self, x):
        B, Cin, Hin, Win = x.shape
        OH = (Hin - 1) * self.Sh - 2 * self.Ph + self.Kh + self.OPh
        OW = (Win - 1) * self.Sw - 2 * self.Pw + self.Kw + self.OPw
        Cout = self.out_channels

        weight = self._conv.weight
        bias = self._conv.bias

        conv_out = torch.empty((B, Cout, OH, OW), dtype=x.dtype, device=x.device)
        grid = (B * Cout,)
        _conv_transpose_kernel[grid](
            x, weight, bias, conv_out,
            B, Cin, Cout, Hin, Win,
            self.Kh, self.Kw, self.Sh, self.Sw, self.Ph, self.Pw, OH, OW,
            BLOCK_H=8, BLOCK_W=8,
        )

        SH = int(round(OH * self.scale_factor))
        SW = int(round(OW * self.scale_factor))
        out = torch.empty((B, Cout, SH, SW), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _bilinear_upsample_kernel[(256,)](
            conv_out, out,
            Cout, OH, OW, SH, SW,
            BLOCK=BLOCK,
        )
        return out
