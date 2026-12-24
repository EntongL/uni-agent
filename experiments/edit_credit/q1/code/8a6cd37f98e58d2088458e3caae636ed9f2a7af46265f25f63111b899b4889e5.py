import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv2d_im2col_gemm(X, W, Y,
                          N, Hi, Wi, Ho, Wo,
                          S, P, OP,
                          Cin: tl.constexpr, Cout: tl.constexpr,
                          KH: tl.constexpr, KW: tl.constexpr,
                          BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # im2col + GEMM equivalent of ConvTranspose2d (without bias).
    #   Y[n,cout,oh,ow] = sum_{c,kh,kw} X[n,c, ih, iw] * W[cout,c,kh,kw]
    #   ih = oh*S + kh - P,  iw = ow*S + kw - S,  ow2 = iw + kw,  oh2 = oh + kh - P
    #   valid only when 0<=ih<Hi,0<=iw<Wi,0<=ow2<Wo,0<=oh2<Ho,oh2>=OP,ow2>=OP
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BM
    n0 = pid_n * BN

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)

    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < (N * Ho * Wo)
    mask_n = offs_n < Cout

    # decompose m -> (n, oh, ow)
    n = offs_m // (Ho * Wo)
    rem = offs_m % (Ho * Wo)
    oh = rem // Wo
    ow = rem % Wo

    # decompose n -> (cout, kh, kw)
    cout = offs_n // (KH * KW)
    remn = offs_n % (KH * KW)
    kh = remn // KW
    kw = remn % KW

    for kb in range(0, Cin, BK):
        ck = kb + offs_k
        mask_k = ck < Cin
        c = ck // (KH * KW)
        remc = ck % (KH * KW)
        kh2 = remc // KW
        kw2 = remc % KW

        ih = oh * S + kh2 - P
        iw = ow * S + kw2 - S
        ow2 = iw + kw2
        oh2 = oh + kh2 - P
        valid_in = mask_m & (ih >= 0) & (ih < Hi) & (iw >= 0) & (iw < Wi) \
            & (ow2 >= 0) & (ow2 < Wo) & (oh2 >= 0) & (oh2 < Ho) \
            & (oh2 >= OP) & (ow2 >= OP)

        xptr = X + n * Cin * Hi * Wi + c * Hi * Wi + ih * Wi + iw
        xv = tl.load(xptr, mask=valid_in & mask_k, other=0.0)          # [BM]

        wptr = W + cout * Cin * KH * KW + c * KH * KW + kh * KW + kw
        wv = tl.load(wptr, mask=mask_n, other=0.0)                     # [BN]

        acc += xv[:, None] * wv[None, :]

    yptr = Y + offs_m[:, None] * Cout + offs_n[None, :]
    tl.store(yptr, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _bias_relu_maxpool_kernel(Y, Bias, O,
                              N, Hi, Wi, Ho, Wo, total,
                              Cin: tl.constexpr, Cout: tl.constexpr):
    # Y holds deconv sums (no bias). Add bias, ReLU, then 2x2 maxpool.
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

        Y = torch.empty((N, Cout, Ho, Wo), device=x.device, dtype=x.dtype)

        BM = 16
        BK = 16
        BN = 16
        grid = (triton.cdiv(N * Ho * Wo, BM), triton.cdiv(Cout * K * K, BN))
        _deconv2d_im2col_gemm[grid](
            x, self.weight, Y,
            N, Hi, Wi, Ho, Wo,
            S, P, OP,
            Cin=Cin, Cout=Cout, KH=K, KW=K,
            BM=BM, BK=BK, BN=BN,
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
