import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convtranspose_kernel(
    X,          # (N, C_in, H, W)
    Wt,         # (C_out, C_in, KH, KW)  transposed weight
    B,          # (C_out,)
    OUT,        # (N, C_out, Hout, Wout)
    N, C_in, C_out, H, W, Hout, Wout,
    KH, KW,
    stride,
    pad,
    out_pad,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid0 = tl.program_id(0)
    ph0 = tl.program_id(1)
    pw0 = tl.program_id(2)

    oc = pid0 // N
    n = pid0 % N

    rh = tl.arange(0, BH)
    rw = tl.arange(0, BW)

    ph = ph0 + rh
    pw = pw0 + rw
    xh_base = ph * stride - pad
    xw_base = pw * stride - pad

    in_base = X + (n * C_in) * H * W
    out_base = OUT + ((n * C_out + oc) * Hout) * Wout

    acc = tl.zeros((BH, BW), dtype=X.dtype.element_ty)

    for ci in tl.range(0, C_in):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                xh = xh_base + kh
                xw = xw_base + kw
                valid = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)
                xv = tl.load(in_base + ci * H * W + xh * W + xw, mask=valid, other=0.0)
                wv = tl.load(Wt + ((oc * C_in + ci) * KH + kh) * KW + kw)
                acc += xv * wv

    bias = tl.load(B + oc)
    y = acc + bias
    y = tl.maximum(y, 0.0)  # ReLU

    tl.store(out_base + oc * Hout * Wout + ph * Wout + pw, y)


@triton.jit
def _maxpool_kernel(
    X,          # (N, C, H, W)
    OUT,        # (N, C, Hout, Wout)
    N, C, H, W, Hout, Wout,
    PS,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid0 = tl.program_id(0)
    oh0 = tl.program_id(1)
    ow0 = tl.program_id(2)

    c = pid0 // N
    n = pid0 % N

    rh = tl.arange(0, BH)
    rw = tl.arange(0, BW)

    oh = oh0 + rh
    ow = ow0 + rw
    ph = oh * PS
    pw = ow * PS

    in_base = X + (n * C + c) * H * W
    out_base = OUT + ((n * C + c) * Hout) * Wout

    m = tl.load(in_base + ph * W + pw)
    for i in tl.range(1, PS):
        for j in tl.range(0, PS):
            v = tl.load(in_base + (ph + i) * W + (pw + j))
            m = tl.maximum(m, v)

    tl.store(out_base + oh * Wout + ow, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias

        # build weight/bias matching ConvTranspose2d defaults (kaiming_uniform)
        w = torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        k = (1.0 / (in_channels * kernel_size * kernel_size)) ** 0.5
        w.uniform_(-k, k)
        self.register_buffer("weight", w)
        if bias:
            b = torch.empty(out_channels)
            b.uniform_(-k, k)
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", torch.empty(0))

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        KH = KW = self.kernel_size
        stride = self.stride
        pad = self.padding
        out_pad = self.output_padding

        Hout = (H - 1) * stride - 2 * pad + out_pad + KH
        Wout = (W - 1) * stride - 2 * pad + out_pad + KW

        x = x.contiguous()
        Wt = self.weight.contiguous()

        inter = torch.empty(N, C_out, Hout, Wout, dtype=x.dtype, device=x.device)

        BH = 4
        BW = 8
        grid = (N * C_out, Hout // BH, Wout // BW)
        _convtranspose_kernel[grid](
            x, Wt, self.bias, inter,
            N, C_in, C_out, H, W, Hout, Wout,
            KH, KW, stride, pad, out_pad,
            BH=BH, BW=BW,
        )

        PS = 2
        Hout2 = Hout // PS
        Wout2 = Wout // PS
        out = torch.empty(N, C_out, Hout2, Wout2, dtype=x.dtype, device=x.device)
        grid2 = (N * C_out, Hout2 // BH, Wout2 // BW)
        _maxpool_kernel[grid2](
            inter, out, N, C_out, Hout, Wout, Hout2, Wout2, PS,
            BH=BH, BW=BW,
        )
        return out
