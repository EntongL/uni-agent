import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(X, W, B, Y,
                   N, Cin, H, Wd,
                   C: tl.constexpr,
                   CIN: tl.constexpr,
                   KH, KW, P,
                   stride_h, stride_w,
                   BM: tl.constexpr):
    """One program computes a (BM x C) tile of one image's output feature map.

    X: [N, Cin, H, Wd] NCHW, W: [C, Cin, KH, KW] OIHW, B: [C], Y: [N, C, Ho, Wo]
    y[m,c] = sum_{cin,ki,kj} x[m,cin,ih,kj] * w[c,cin,ki,kj] + b[c]   (RAW, no ReLU)
    Accumulated in fp32 regardless of storage dtype; the (BM x C) acc stays 2D.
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
    for cin in range(CIN):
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

    ob = Y + (n * C + offs_c[None, :]) * Ho * Wo + offs_m[:, None]
    tl.store(ob, acc, mask=valid_m[:, None])


@triton.jit
def _relu_kernel(X, Y, total, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _clamp_kernel(X, Y, total, BM: tl.constexpr):
    """y = min(x, 0.5)  -- exactly torch.minimum(x, tensor(0.5)); NO floor."""
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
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

    def forward(self, x):
        # Match the reference compute dtype (nn.Conv2d keeps fp32). The reference
        # input is fp32 and its output is fp32; store intermediates and the final
        # result in fp32 so bf16 storage error is removed.
        cur = x.contiguous().to(torch.float32)
        dev = cur.device
        N, Cin, H, Wd = cur.shape
        C = self.out_channels
        KH = KW = self.kernel_size
        P = self.padding
        sh = sw = self.stride
        Ho = (H + 2 * P - KH) // sh + 1
        Wo = (Wd + 2 * P - KW) // sw + 1
        total = N * C * Ho * Wo
        BM = 64
        C0 = triton.cdiv(Ho * Wo, BM)
        BM2 = 256

        # Layer 0: conv + ReLU
        y0 = torch.empty((N, C, Ho, Wo), device=dev, dtype=torch.float32)
        _conv2d_kernel[(N * C0,)](
            cur, self.weights[0], self.biases[0], y0,
            N, Cin, H, Wd,
            C=C, CIN=Cin,
            KH=KH, KW=KW, P=P,
            stride_h=sh, stride_w=sw,
            BM=BM,
        )
        y = torch.empty_like(y0)
        _relu_kernel[(triton.cdiv(total, BM2),)](y0, y, total, BM=BM2)

        # Layers 1..num_layers-1: conv + ReLU
        for i in range(1, self.num_layers):
            yc = torch.empty((N, C, Ho, Wo), device=dev, dtype=torch.float32)
            _conv2d_kernel[(N * C0,)](
                y, self.weights[i], self.biases[i], yc,
                N, C, Ho, Wo,
                C=C, CIN=C,
                KH=KH, KW=KW, P=P,
                stride_h=1, stride_w=1,
                BM=BM,
            )
            y = torch.empty_like(yc)
            _relu_kernel[(triton.cdiv(total, BM2),)](yc, y, total, BM=BM2)

        # Final clamp: y = min(y, 0.5)
        out = torch.empty_like(y)
        _clamp_kernel[(triton.cdiv(total, BM2),)](y, out, total, BM=BM2)
        return out
