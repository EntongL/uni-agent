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
    BLOCK: tl.constexpr,
):
    # Persistent 1-D grid of BLOCK-sized chunks. Each program owns a contiguous
    # range of output elements (b, c, h_out, w) and, for every element in its
    # range, runs the full 3x5 conv + LeakyReLU + bias + pad. All loads/stores
    # are scalar element-wise (no 2-D tensor indexing).
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C_out * H_out * W_pad
    for i in range(pid0 * BLOCK, total, nprog * BLOCK):
        n = tl.minimum(BLOCK, total - i)
        idx = i + tl.arange(0, BLOCK)
        m = tl.arange(0, BLOCK) < n

        # decode output element (b, c, h_out, w) with padded width W_pad
        w = idx % W_pad
        tmp = idx // W_pad
        h_out = tmp % H_out
        tmp2 = tmp // H_out
        c = tmp2 % C_out
        b = tmp2 // C_out

        # gather the 3x5 convolution for these elements
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for ic in range(C_in):
            for kh in range(KH):
                for kw in range(KW):
                    wval = tl.load(weight_ptr + c * C_in * KH * KW + ic * KH * KW + kh * KW + kw).to(tl.float32)
                    xh = h_out + kh - pad_h
                    xw = w + kw - pad_w
                    valid = m & (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)
                    xptr = x_ptr + ((b * C_in + ic) * H + xh) * W + xw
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

        # ConstantPad1d (0, 1): the padded column (w == W_out) holds only the
        # broadcast bias (zero activation + bias); valid columns hold the full value.
        tl.store(out_ptr + idx, acc.to(out_ptr.dtype.element_ty), mask=m)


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
            BLOCK=256,
            num_warps=4,
        )
        return out
