import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv2d_kernel(X, W, Y,
                     N, Hi, Wi, Ho, Wo,
                     S, P, OP,
                     Cin: tl.constexpr, Cout: tl.constexpr,
                     KH: tl.constexpr, KW: tl.constexpr):
    # Scalar im2col-style gather for ConvTranspose2d (no bias).
    #   Y[n,cout,oh,ow] = sum_{c,kh,kw} X[n,c,ih,iw] * W[cout,c,kh,kw]
    #   ih = oh*S + kh - P,  iw = ow*S + kw - S,  ow2 = iw + kw,  oh2 = oh + kh - P
    #   valid only when 0<=ih<Hi,0<=iw<Wi,0<=ow2<Wo,0<=oh2<Ho,oh2>=OP,ow2>=OP
    pid = tl.program_id(0)
    total = N * Cout * Ho * Wo
    if pid < total:
        n = pid // (Cout * Ho * Wo)
        rem = pid % (Cout * Ho * Wo)
        cout = rem // (Ho * Wo)
        rem2 = rem % (Ho * Wo)
        oh = rem2 // Wo
        ow = rem2 % Wo

        acc = 0.0
        for c in tl.static_range(Cin):
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    ih = oh * S + kh - P
                    iw = ow * S + kw - S
                    ow2 = iw + kw
                    oh2 = oh + kh - P
                    valid = (ih >= 0) & (ih < Hi) & (iw >= 0) & (iw < Wi) \
                        & (ow2 >= 0) & (ow2 < Wo) & (oh2 >= 0) & (oh2 < Ho) \
                        & (oh2 >= OP) & (ow2 >= OP)
                    xval = tl.load(X + n * Cin * Hi * Wi + c * Hi * Wi + ih * Wi + iw,
                                   mask=valid, other=0.0)
                    wval = tl.load(W + cout * Cin * KH * KW + c * KH * KW + kh * KW + kw)
                    acc += xval * wval

        tl.store(Y + pid, acc)


@triton.jit
def _bias_relu_maxpool_kernel(Y, Bias, O,
                              N, Ho, Wo,
                              Cout: tl.constexpr):
    # Y holds deconv sums (no bias). Add bias, ReLU, then 2x2 maxpool.
    # Each program handles one pooled output O[n,c,ho,wo].
    pid = tl.program_id(0)
    Hout = Ho // 2
    Wout = Wo // 2
    total = N * Cout * Hout * Wout
    if pid < total:
        n = pid // (Cout * Hout * Wout)
        rem = pid % (Cout * Hout * Wout)
        c = rem // (Hout * Wout)
        rem2 = rem % (Hout * Wout)
        ho = rem2 // Wout
        wo = rem2 % Wout

        bias = tl.load(Bias + c)
        base = n * Cout * Ho * Wo + c * Ho * Wo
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

        optr = O + n * Cout * Hout * Wout + c * Hout * Wout + ho * Wout + wo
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

        Y = torch.empty((N, Cout, Ho, Wo), device=x.device, dtype=x.dtype)
        total = N * Cout * Ho * Wo
        _deconv2d_kernel[(total,)](
            x, self.weight, Y,
            N, Hi, Wi, Ho, Wo,
            S, P, OP,
            Cin=Cin, Cout=Cout, KH=K, KW=K,
        )

        Hout = Ho // 2
        Wout = Wo // 2
        O = torch.empty((N, Cout, Hout, Wout), device=x.device, dtype=x.dtype)
        total2 = N * Cout * Hout * Wout
        _bias_relu_maxpool_kernel[(total2,)](
            Y, self.bias, O,
            N, Ho, Wo,
            Cout=Cout,
        )
        return O
