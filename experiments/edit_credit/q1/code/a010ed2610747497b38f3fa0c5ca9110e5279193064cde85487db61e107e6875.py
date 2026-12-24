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
    B, C_in, C_out, H, W,
    H_out, W_out, W_pad,
    KH, KW,
    pad_h, pad_w,
    negative_slope,
    HAS_CB: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    total = C_out * H_out * W_out
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid0, total, nprog):
        c = idx // (H_out * W_out)
        rem = idx % (H_out * W_out)
        h_out = rem // W_out
        w_out = rem % W_out

        bh = tl.arange(0, BLOCK_H)
        bw = tl.arange(0, BLOCK_W)
        b = tl.arange(0, BLOCK_H)  # batch tile (BLOCK_H <= B)
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ic in range(C_in):
            for kh in range(KH):
                for kw in range(KW):
                    wval = tl.load(weight_ptr + c * C_in * KH * KW + ic * KH * KW + kh * KW + kw).to(tl.float32)
                    xh = h_out + kh - pad_h + bh
                    xw = w_out + kw - pad_w + bw
                    valid = (xh[:, None] >= 0) & (xh[:, None] < H) & (xw[None, :] >= 0) & (xw[None, :] < W) & (b[:, None] < B)
                    xptr = x_ptr + ((b[:, None] * C_in + ic) * H + xh[:, None]) * W + xw[None, :]
                    xv = tl.load(xptr, mask=valid, other=0.0).to(tl.float32)
                    acc += wval * xv

        # conv bias (added before activation, as in nn.Conv2d)
        if HAS_CB:
            cb = tl.load(cbias_ptr + c).to(tl.float32)
            acc += cb

        # LeakyReLU
        acc = tl.where(acc >= 0.0, acc, negative_slope * acc)

        # extra bias (added AFTER activation, as in reference: x + self.bias)
        if HAS_EXTRA:
            eb = tl.load(extra_bias_ptr + c).to(tl.float32)
            acc += eb

        # Store valid output (width < W_out) at width offset 0.
        outw = w_out + bw
        row_base = b * (C_out * H_out * W_pad) + c * (H_out * W_pad) + h_out * W_pad
        optr = out_ptr + row_base[:, None] + outw[None, :]
        tl.store(optr, acc.to(optr.dtype.element_ty),
                 mask=(b[:, None] < B) & (outw[None, :] < W_out))

        # ConstantPad1d (0, 1): the padded column (width == W_out) is zero
        # before the broadcast bias, so it equals just the extra bias.
        padw = w_out + W_out
        pptr = out_ptr + row_base[:, None] + padw[None, :]
        if HAS_EXTRA:
            pad_val = tl.load(extra_bias_ptr + c).to(tl.float32)
            tl.store(pptr, pad_val.to(pptr.dtype.element_ty), mask=b[:, None] < B)
        else:
            tl.store(pptr, tl.zeros((BLOCK_H,), dtype=pptr.dtype.element_ty), mask=b[:, None] < B)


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

        grid = (256,)
        _conv2d_leaky_pad_bias_kernel[grid](
            x, weight, cbias, self.bias, out,
            B, C_in, C_out, H, W,
            H_out, W_out, W_pad,
            KH, KW,
            pad_h, pad_w,
            self.negative_slope,
            HAS_CB=has_cb,
            HAS_EXTRA=True,
            BLOCK_H=16,
            BLOCK_W=8,
            num_warps=4,
        )
        return out
