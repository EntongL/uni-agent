import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, O,
    H, W,          # input spatial
    Ho, Wo,        # output spatial
    kH, kW,
    padH, padW,
    dH, dW,
    stride_h, stride_w,
    nht, nwt,      # number of h tiles, w tiles
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_no = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_n = pid_no // O
    pid_o = pid_no % O

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    # output pixel offsets within this program's tile
    offs_h = h0 + tl.arange(0, BLOCK_H)
    offs_w = w0 + tl.arange(0, BLOCK_W)

    # accumulate over C, kH, kW
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for kh in tl.range(0, kH):
        for kw in tl.range(0, kW):
            for c in tl.range(0, C):
                # input coordinate for each output pixel
                ih = offs_h * stride_h - padH + kh * dH
                iw = offs_w * stride_w - padW + kw * dW

                # input x is [N, C, H, W]
                x_base = x_ptr + pid_n * C * H * W + c * H * W
                # gather element [ih, iw] for each (h,w) output pixel
                xm = tl.load(
                    x_base + ih[:, None] * W + iw[None, :],
                    mask=(ih[:, None] >= 0) & (ih[:, None] < H) & (iw[None, :] >= 0) & (iw[None, :] < W),
                    other=0.0,
                )
                # weight [O, C, kH, kW]
                wm = tl.load(w_ptr + (pid_o * C + c) * kH * kW + kh * kW + kw)
                acc += xm * wm

    if HAS_BIAS:
        bias = tl.load(b_ptr + pid_o)
        acc += bias

    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    # out [N, O, Ho, Wo]
    out_base = out_ptr + (pid_n * O + pid_o) * Ho * Wo
    oh = offs_h
    ow = offs_w
    omask = (oh[:, None] < Ho) & (ow[None, :] < Wo)
    tl.store(out_base + oh[:, None] * Wo + ow[None, :], acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kH = kernel_size[0]
            self.kW = kernel_size[1]
        else:
            self.kH = kernel_size
            self.kW = kernel_size
        if isinstance(stride, (tuple, list)):
            self.stride_h = stride[0]
            self.stride_w = stride[1]
        else:
            self.stride_h = stride
            self.stride_w = stride
        if isinstance(padding, (tuple, list)):
            self.padH = padding[0]
            self.padW = padding[1]
        else:
            self.padH = padding
            self.padW = padding
        if isinstance(dilation, (tuple, list)):
            self.dH = dilation[0]
            self.dW = dilation[1]
        else:
            self.dH = dilation
            self.dW = dilation
        self.has_bias = bool(bias)

    def forward(self, x):
        N, C, H, W = x.shape
        O = self.out_channels
        Ho = (H + 2 * self.padH - self.dH * (self.kH - 1) - 1) // self.stride_h + 1
        Wo = (W + 2 * self.padW - self.dW * (self.kW - 1) - 1) // self.stride_w + 1

        out = torch.empty((N, O, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_H = 64
        BLOCK_W = 64
        nht = triton.cdiv(Ho, BLOCK_H)
        nwt = triton.cdiv(Wo, BLOCK_W)
        grid = (N * O, nht, nwt)

        _conv2d_clamp_kernel[grid](
            x, self.conv2d.weight, self.conv2d.bias if self.has_bias else x, out,
            N, C, O,
            H, W,
            Ho, Wo,
            self.kH, self.kW,
            self.padH, self.padW,
            self.dH, self.dW,
            self.stride_h, self.stride_w,
            nht, nwt,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            HAS_BIAS=self.has_bias,
        )
        return out
