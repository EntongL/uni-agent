import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_leaky_pad_bias_kernel(
    x_ptr,
    weight_ptr,
    cbias_ptr,
    extra_bias_ptr,
    out_ptr,
    C_in, C_out, H, W,
    H_out, W_out, W_pad,
    KH, KW,
    pad_h, pad_w,
    negative_slope,
    HAS_CB: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # 2-D grid: axis 0 = (c, h_out), axis 1 = batch b. No loops over the
    # problem dimensions; each program handles one (b, c, h_out) row of the
    # output and tiles the width with a fixed block.
    pid0 = tl.program_id(0)
    b = tl.program_id(1)
    c = pid0 // H_out
    h_out = pid0 % H_out

    bw = tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in range(C_in):
        for kh in range(KH):
            for kw in range(KW):
                wval = tl.load(weight_ptr + c * C_in * KH * KW + ic * KH * KW + kh * KW + kw).to(tl.float32)
                xh = h_out + kh - pad_h
                xw = kw - pad_w + bw
                valid = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)
                xptr = x_ptr + (b * C_in + ic) * H * W + xh * W + xw
                xv = tl.load(xptr, mask=valid, other=0.0).to(tl.float32)
                acc += wval * xv

    # conv bias (nn.Conv2d adds it before activation)
    if HAS_CB:
        cb = tl.load(cbias_ptr + c).to(tl.float32)
        acc += cb

    # LeakyReLU
    acc = tl.where(acc >= 0.0, acc, negative_slope * acc)

    # extra bias (reference adds it AFTER activation: x = x + self.bias)
    if HAS_EXTRA:
        eb = tl.load(extra_bias_ptr + c).to(tl.float32)
        acc += eb

    # Store the valid region (width < W_out) at output-width offset 0.
    outw = bw
    row_base = b * (C_out * H_out * W_pad) + c * (H_out * W_pad) + h_out * W_pad
    optr = out_ptr + row_base + outw
    tl.store(optr, acc.to(optr.dtype.element_ty), mask=outw < W_out)

    # ConstantPad1d (0, 1): the single padded column (width == W_out) is zero
    # before the broadcast bias, so it equals just the extra bias.
    padw = W_out
    pptr = out_ptr + row_base + padw
    if HAS_EXTRA:
        pb = tl.load(extra_bias_ptr + c).to(tl.float32)
        tl.store(pptr, pb.to(pptr.dtype.element_ty))
    else:
        tl.store(pptr, tl.zeros((1,), dtype=pptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.negative_slope = negative_slope

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_out = self.conv.out_channels
        KH, KW = self.conv.kernel_size
        pad_h, pad_w = self.conv.padding
        H_out = H + 2 * pad_h - KH + 1
        W_out = W + 2 * pad_w - KW + 1
        W_pad = W_out + 1  # ConstantPad1d (0, 1)

        out = torch.empty((B, C_out, H_out, W_pad), device=x.device, dtype=x.dtype)

        weight = self.conv.weight
        cbias = self.conv.bias
        has_cb = cbias is not None

        grid = (C_out * H_out, B)
        _conv2d_leaky_pad_bias_kernel[grid](
            x, weight, cbias, self.bias, out,
            C_in, C_out, H, W,
            H_out, W_out, W_pad,
            KH, KW,
            pad_h, pad_w,
            self.negative_slope,
            HAS_CB=has_cb,
            HAS_EXTRA=True,
            BLOCK_W=256,
            num_warps=4,
        )
        return out
