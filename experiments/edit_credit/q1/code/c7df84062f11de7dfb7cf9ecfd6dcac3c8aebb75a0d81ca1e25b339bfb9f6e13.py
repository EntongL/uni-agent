import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv2d_kernel(X, W, Bias, Y,
                     N, Cin, Cout, Hi, Wi, Ho, Wo,
                     K, S, P, OP,
                     BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    m0 = pid_m * BM
    n0 = pid_n * BN

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)

    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < N
    mask_n = offs_n < Cout

    for kb in range(0, K, BK):
        k = kb + offs_k
        mask_k = k < K

        b = k // (Cin * Hi * Wi)
        rem = k % (Cin * Hi * Wi)
        c = rem // (Hi * Wi)
        rem2 = rem % (Hi * Wi)
        kh = rem2 // Wi
        kw = rem2 % Wi

        # input pixel location for each (b,c,kh,kw) [BK]
        ih = (m0 + tl.arange(0, BM)) // Wo + kh - P
        iw = (m0 + tl.arange(0, BM)) % Wo + kw - S

        # output pixel location for each n [BN]
        oh = n0 + tl.arange(0, BN)
        ow = (n0 + tl.arange(0, BN)) % Wo
        owc = (n0 + tl.arange(0, BN)) // Wo
        ow2 = ow + kw
        ohc = oh + kh - P

        # x: [BK, BM]
        xptr = X + b[:, None] * Cin * Hi * Wi + c[:, None] * Hi * Wi \
            + ih[None, :] * Wi + iw[None, :]
        x = tl.load(xptr, mask=(mask_k[:, None] & mask_m[None, :]), other=0.0)

        # w: [BK, BN]
        wptr = W + k[:, None] * Cout + tl.arange(0, BN)[None, :]
        w = tl.load(wptr, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)

        acc += tl.dot(tl.trans(x), w)

    bias = tl.load(Bias + tl.arange(0, BN), mask=mask_n, other=0.0)
    acc += bias[None, :]

    yptr = Y + (m0 + tl.arange(0, BM))[:, None] * Cout + tl.arange(0, BN)[None, :]
    tl.store(yptr, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _relu_maxpool_kernel(Y, O,
                         N, Cin, Cout, Ho, Wo, total):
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

        base = n * Cin * Ho * Wo + c * Ho * Wo
        o0 = ho * 2
        o1 = o0 + 1

        v00 = tl.load(Y + base + o0 * Wo + wo)
        v10 = tl.load(Y + base + o1 * Wo + wo)
        v01 = tl.load(Y + base + o0 * Wo + (wo + 1))
        v11 = tl.load(Y + base + o1 * Wo + (wo + 1))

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
        grid = (triton.cdiv(N, BM), triton.cdiv(Cout, BN), triton.cdiv(K, BK))
        _deconv2d_kernel[grid](
            x, self.weight, self.bias, Y,
            N, Cin, Cout, Hi, Wi, Ho, Wo,
            K, S, P, OP,
            BM=BM, BK=BK, BN=BN,
        )

        Hout = Ho // 2
        Wout = Wo // 2
        O = torch.empty((N, Cout, Hout, Wout), device=x.device, dtype=x.dtype)
        total = N * Cout * Hout * Wout
        grid2 = (256,)
        _relu_maxpool_kernel[grid2](
            Y, O,
            N, Cin, Cout, Ho, Wo, total,
        )
        return O
