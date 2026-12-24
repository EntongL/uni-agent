import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_deconv_relu_pool(X, W, B, OUT,
                           IC, OC, H, Wd,
                           K: tl.constexpr, S: tl.constexpr,
                           P: tl.constexpr, OP: tl.constexpr,
                           H_OUT, W_OUT,
                           H_POOL, W_POOL,
                           CKB: tl.constexpr):
    """Single fused Triton kernel: ConvTranspose2d -> ReLU -> MaxPool2d(2,2).

    X:   [B, IC, H, Wd]      input
    W:   [OC, IC, K, K]       deconv weight
    B:   [OC]                 bias
    OUT: [B, OC, H_POOL, W_POOL]

    Grid = B * OC * H_POOL * W_POOL (each program writes exactly one output
    element, looping over the (2x2) x (KxK) deconv contribution tile).
    """
    pid = tl.program_id(0)
    pw = pid % W_POOL
    tmp = pid // W_POOL
    ph = tmp % H_POOL
    tmp = tmp // H_POOL
    oc = tmp % OC
    b = tmp // OC

    c = tl.arange(0, CKB)
    cmask = c < IC

    acc = float("-inf")
    for i in tl.static_range(2):
        for j in tl.static_range(2):
            h = 2 * ph + i
            w = 2 * pw + j
            # ConvTranspose2d: sum over ic, u, v of x[b, ic, ih, iw] * w[oc, ic, u, v]
            #   where u = h - S*ih, v = w - S*iw.
            s = tl.zeros((CKB,), dtype=X.dtype.element_ty)
            for u in tl.static_range(K):
                for v in tl.static_range(K):
                    ih = (h - u) // S
                    iw = (w - v) // S
                    inb = ((h - u) % S == 0) & ((w - v) % S == 0) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
                    xoff = ((b * IC + c) * H + ih) * Wd + iw
                    xv = tl.load(X + xoff, mask=cmask & inb, other=0.0)
                    woff = ((oc * IC + c) * K + u) * K + v
                    wv = tl.load(W + woff, mask=cmask, other=0.0)
                    s += xv * wv
            val = tl.load(B + oc) + tl.sum(s)
            # ReLU
            val = tl.maximum(val, 0.0)
            acc = tl.maximum(acc, val)

    tl.store(OUT + ((b * OC + oc) * H_POOL + ph) * W_POOL + pw, acc)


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
        self.bias = bias

        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        B, IC, H, Wd = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding

        H_OUT = (H - 1) * S - 2 * P + K + OP
        W_OUT = (Wd - 1) * S - 2 * P + K + OP
        H_POOL = (H_OUT - 2) // 2 + 1
        W_POOL = (W_OUT - 2) // 2 + 1

        dev = x.device
        dtype = x.dtype
        out = torch.empty((B, OC, H_POOL, W_POOL), device=dev, dtype=dtype)

        w = self.deconv.weight
        b = self.deconv.bias

        grid = (B * OC * H_POOL * W_POOL,)
        _fused_deconv_relu_pool[grid](
            x, w, b, out,
            IC, OC, H, Wd,
            K, S, P, OP,
            H_OUT, W_OUT,
            H_POOL, W_POOL,
            CKB=triton.next_power_of_2(IC),
        )

        return out
