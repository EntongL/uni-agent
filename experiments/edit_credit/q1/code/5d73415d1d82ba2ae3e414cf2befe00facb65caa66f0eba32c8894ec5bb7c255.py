import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_pad_bias_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    N, C, OC, H, W, KH, KW,
    pad_h, pad_w,
    negative_slope,
    num_pixels,
):
    # out[n, oc, h, w2] where w2 in [0, W+1).
    # For w2 < W: leakyrelu(conv) + bias[oc]
    # For w2 == W: 0.0 + bias[oc]   (ConstantPad1d appends a zero column, then + bias)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    W2 = W + 1

    for p in range(pid, num_pixels, npg):
        n = p // (OC * H * W2)
        rem = p % (OC * H * W2)
        oc = rem // (H * W2)
        rem2 = rem % (H * W2)
        h = rem2 // W2
        w2 = rem2 % W2

        bval = tl.load(bias_ptr + oc).to(tl.float32)

        if w2 < W:
            # Kahan compensated summation in fp32 to minimize rounding drift.
            acc = 0.0
            c = 0.0
            for ic in range(C):
                for kh in range(KH):
                    ih = h - pad_h + kh
                    ih_ok = (ih >= 0) & (ih < H)
                    for kw in range(KW):
                        iw = w2 - pad_w + kw
                        iw_ok = (iw >= 0) & (iw < W)
                        if ih_ok & iw_ok:
                            xv = tl.load(x_ptr + (n * C + ic) * H * W + ih * W + iw)
                            wv = tl.load(w_ptr + (oc * C + ic) * KH * KW + kh * KW + kw)
                            t = xv.to(tl.float32) * wv.to(tl.float32)
                            y = t - c
                            s = acc + y
                            c = (s - acc) - y
                            acc = s
            cb = tl.load(cb_ptr + oc).to(tl.float32)
            acc = acc + cb
            acc = tl.where(acc > 0.0, acc, negative_slope * acc)
            val = acc + bval
        else:
            val = bval

        tl.store(out_ptr + p, val.to(out_ptr.dtype.element_ty))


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

        x = x.contiguous()
        weight = self.conv.weight
        conv_bias = self.conv.bias

        out = torch.empty((N, OC, H, W2), dtype=x.dtype, device=x.device)
        num_pixels = N * OC * H * W2
        _conv_leaky_pad_bias_kernel[(256,)](
            x, weight, conv_bias, self.bias, out,
            N, C, OC, H, W, self.KH, self.KW,
            self.pad_h, self.pad_w,
            self.negative_slope,
            num_pixels,
            num_warps=4,
        )
        return out
