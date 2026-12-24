import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv2d_scatter_kernel(X, W, Bias, Y,
                             N, Hi, Wi, Ho, Wo,
                             S, P, OP,
                             Cin: tl.constexpr, Cout: tl.constexpr,
                             BC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr):
    # grid: (cdiv(N*Hi*Wi, BC),)  -> each program handles a tile of (b, ih, iw)
    pid = tl.program_id(0)

    off = pid * BC + tl.arange(0, BC)
    mask_b = off < (N * Hi * Wi)
    b = off // (Hi * Wi)
    rem = off % (Hi * Wi)
    ih = rem // Wi
    iw = rem % Wi

    # x tile [BC, Cin]
    cidx = tl.arange(0, Cin)
    xptr = X + b[:, None] * Cin * Hi * Wi + cidx[None, :] * Hi * Wi + ih[:, None] * Wi + iw[:, None]
    xv = tl.load(xptr, mask=mask_b[:, None], other=0.0)

    # kh, kw
    khv = tl.arange(0, KH)
    kwv = tl.arange(0, KW)
    oh = ih[:, None] * S + khv[None, :] - P            # [BC, KH]
    ow = iw[:, None] * S + kwv[None, :] - S
    ow2 = ow + kwv[None, :]                             # [BC, KH, KW]

    # 4D views (add a singleton Cout axis at index 1)
    oh4 = oh[:, None, None, :]                          # [BC, 1, KH, KW]
    ow24 = ow2[:, None, None, :]                        # [BC, 1, KH, KW]

    valid = mask_b[:, None, None] & (oh4 >= 0) & (oh4 < Ho) \
        & (ow24 >= 0) & (ow24 < Wo) & (oh4 >= OP) & (ow24 >= OP)   # [BC,1,KH,KW]

    # w tile [Cin, Cout, KH, KW]
    cout = tl.arange(0, Cout)
    wptr = W + cout[None, :, None, None] * Cin * KH * KW \
        + cidx[:, None, None, None] * KH * KW \
        + khv[None, None, :, None] * KW \
        + kwv[None, None, None, :]
    wv = tl.load(wptr)

    # contributions [BC, Cout, KH, KW]
    contrib = xv[:, None, None, None] * wv
    Ybase = Y + b[:, None, None, None] * Cout * Ho * Wo \
        + cout[None, :, None, None] * Ho * Wo \
        + oh4 * Wo + ow24
    tl.store(Ybase, contrib, mask=valid)


@triton.jit
def _bias_relu_maxpool_kernel(Y, Bias, O,
                              N, Hi, Wi, Ho, Wo, total,
                              Cin: tl.constexpr, Cout: tl.constexpr):
    # Y holds scatter sums (no bias). Add bias, ReLU, then 2x2 maxpool.
    Hout = Ho // 2
    Wout = Wo // 2
    nplane = Cout * Hout * Wout
    start = tl.program_id(0) * tl.num_programs(0)
    for i in range(start, total, tl.num_programs(0)):
        n = i // nplane
        rem = i % nplane
        c = rem // (Hout * Wout)
        rem2 = rem % (Hout * Wout)
        ho = rem2 // Wout
        wo = rem2 % Wout

        bias = tl.load(Bias + c)
        base = n * Cin * Ho * Wo + c * Ho * Wo
        o0 = ho * 2
        o1 = o0 + 1

        v00 = tl.load(Y + base + o0 * Wo + wo) + bias
        v10 = tl.load(Y + base + o1 * Wo + wo) + bias
        v01 = tl.load(Y + base + o0 * Wo + (wo + 1)) + bias
        v11 = tl.load(Y + base + o1 * Wo + (wo + 1)) + bias

        v00 = tl.maximum(v00, 0.0)
        v10 = tl.maximum(v10, 0.0)
        v01 = tl.maximum(v01, 0.0)
        v11 = tl.maximum(v11, 0.0)

        m = tl.maximum(tl.maximum(v00, v10), tl.maximum(v01, v11))

        optr = O + n * Cin * Hout * Wout + c * Hout * Wout + ho * Wout + wo
        tl.store(optr, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        self.weight = self.deconv.weight
        self.bias = self.deconv.bias
        Ho = (32 - 1) * stride - 2 * padding + output_padding + kernel_size
        Wo = (32 - 1) * stride - 2 * padding + output_padding + kernel_size
        self.Ho = Ho
        self.Wo = Wo

    def forward(self, x):
        N, Cin, Hi, Wi = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        Ho = self.Ho
        Wo = self.Wo

        Y = torch.zeros((N, Cout, Ho, Wo), device=x.device, dtype=x.dtype)

        BC = 64
        grid = (triton.cdiv(N * Hi * Wi, BC),)
        _deconv2d_scatter_kernel[grid](
            x, self.weight, self.bias, Y,
            N, Hi, Wi, Ho, Wo,
            S, P, OP,
            Cin=Cin, Cout=Cout, BC=BC, KH=K, KW=K,
        )

        Hout = Ho // 2
        Wout = Wo // 2
        O = torch.empty((N, Cout, Hout, Wout), device=x.device, dtype=x.dtype)
        total = N * Cout * Hout * Wout
        _bias_relu_maxpool_kernel[(256,)](
            Y, self.bias, O,
            N, Hi, Wi, Ho, Wo, total,
            Cin=Cin, Cout=Cout,
        )
        return O
