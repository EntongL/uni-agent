import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(X, W, B, Y,
                   N, Cin, H, Wd,
                   C: tl.constexpr,
                   KH, KW, P,
                   stride_h, stride_w,
                   BM: tl.constexpr):
    """One program computes a (BM x C) tile of one image's output feature map.

    X: [N, Cin, H, Wd] NCHW, W: [C, Cin, KH, KW] OIHW, B: [C], Y: [N, C, Ho, Wo]
    y[m,c] = sum_{cin,ki,kj} x[m,cin,ih,kj] * w[c,cin,ki,kj] + b[c],
    accumulated over a scalar tap loop so the (BM x C) accumulator stays 2D.
    """
    pid = tl.program_id(0)
    C0 = tl.num_programs(0) // N
    n = pid // C0
    cc = pid % C0

    Ho = (H + 2 * P - KH) // stride_h + 1
    Wo = (Wd + 2 * P - KW) // stride_w + 1
    total = Ho * Wo
    r = cc * BM
    r0 = tl.minimum(r, total - BM)

    offs_m = r0 + tl.arange(0, BM)
    offs_c = tl.arange(0, C)
    valid_m = offs_m < total
    oh = offs_m // Wo
    ow = offs_m % Wo

    acc = tl.zeros((BM, C), dtype=tl.float32)
    for cin in range(Cin):
        for ki in range(KH):
            for kj in range(KW):
                ih = oh * stride_h + ki + (P - KH // 2)
                iw = ow * stride_w + kj + (P - KW // 2)
                xb = X + (n * Cin + cin) * H * Wd + ih * Wd + iw
                mask = valid_m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
                a = tl.load(xb, mask=mask, other=0.0).to(tl.float32)  # (BM,)
                w = tl.load(W + offs_c[None, :] * Cin * KH * KW
                            + cin * KH * KW + ki * KW + kj).to(tl.float32)  # (1, C)
                acc += a[:, None] * w

    bias = tl.load(B + offs_c).to(tl.float32)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)  # fused ReLU

    ob = Y + (n * C + offs_c[None, :]) * Ho * Wo + offs_m[:, None]
    tl.store(ob, acc, mask=valid_m[:, None])


@triton.jit
def _clamp_kernel(X, Y, total, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.5).to(tl.float32)
    y = tl.minimum(x, 0.5)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        self.num_layers = layer_config[0] + 1
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
            if i == 0 else
            nn.Parameter(torch.empty(out_channels, out_channels, kernel_size, kernel_size))
            for i in range(self.num_layers)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.empty(out_channels))
            for _ in range(self.num_layers)
        ])

    def _conv(self, cur, Cin, H, Wd, Ho, Wo, i):
        C = self.out_channels
        KH = KW = self.kernel_size
        P = self.padding
        sh = sw = self.stride
        y = torch.empty((cur.shape[0], C, Ho, Wo), device=cur.device, dtype=cur.dtype)
        BM = 64
        C0 = triton.cdiv(Ho * Wo, BM)
        _conv2d_kernel[(cur.shape[0] * C0,)](
            cur, self.weights[i], self.biases[i], y,
            cur.shape[0], Cin, H, Wd,
            C=C,
            KH=KH, KW=KW, P=P,
            stride_h=sh, stride_w=sw,
            BM=BM,
        )
        return y

    def forward(self, x):
        cur = x.contiguous()
        N, Cin, H, Wd = cur.shape
        C = self.out_channels
        P = self.padding
        sh = sw = self.stride
        KH = KW = self.kernel_size
        Ho = (H + 2 * P - KH) // sh + 1
        Wo = (Wd + 2 * P - KW) // sw + 1

        results = []
        for i in range(self.num_layers):
            cur = self._conv(cur, Cin, H, Wd, Ho, Wo, i)
            results.append(cur)
            Cin = C

        out = torch.empty_like(cur)
        total = N * C * Ho * Wo
        BM2 = 256
        _clamp_kernel[(triton.cdiv(total, BM2),)](cur, out, total, BM=BM2)
        results.append(out)
        return results
