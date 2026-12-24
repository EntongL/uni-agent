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
    BLOCK: tl.constexpr,
):
    # one program handles one (c, h_out, w_out) for a single batch element
    total = C_out * H_out * W_out
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid0, total, nprog):
        c = idx // (H_out * W_out)
        rem = idx % (H_out * W_out)
        h_out = rem // W_out
        w_out = rem % W_out

        acc = 0.0
        for ic in range(C_in):
            for kh in range(KH):
                for kw in range(KW):
                    wval = tl.load(weight_ptr + c * C_in * KH * KW + ic * KH * KW + kh * KW + kw).to(tl.float32)
                    xh = h_out + kh - pad_h
                    xw = w_out + kw - pad_w
                    if (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W):
                        xv = tl.load(x_ptr + (ic * H + xh) * W + xw).to(tl.float32)
                        acc += wval * xv

        # LeakyReLU
        acc = tl.where(acc >= 0.0, acc, negative_slope * acc)

        # bias (conv bias broadcast over HW, then ConstantPad1d (0,1) along width)
        if HAS_CB:
            cb = tl.load(cbias_ptr + c).to(tl.float32)
            acc += cb
        if HAS_EXTRA:
            eb = tl.load(extra_bias_ptr + c).to(tl.float32)
            acc += eb

        # store this output pixel into every padded width column w_out .. W_pad-1
        col = tl.arange(0, BLOCK)
        outw = w_out + col
        optr = out_ptr + (c * H_out + h_out) * W_pad + outw
        tl.store(optr, tl.full((BLOCK,), acc, dtype=out_ptr.dtype.element_ty),
                 mask=col < W_pad)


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
        BLOCK = 8
        grid = (256,)

        for n in range(B):
            _conv2d_leaky_pad_bias_kernel[grid](
                x[n], weight, cbias, self.bias, out[n],
                C_in, C_out, H, W,
                H_out, W_out, W_pad,
                KH, KW,
                pad_h, pad_w,
                self.negative_slope,
                HAS_CB=has_cb,
                HAS_EXTRA=True,
                BLOCK=BLOCK,
                num_warps=4,
            )
        return out
