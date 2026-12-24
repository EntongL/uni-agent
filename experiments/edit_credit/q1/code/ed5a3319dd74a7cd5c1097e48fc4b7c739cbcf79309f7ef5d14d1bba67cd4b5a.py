import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Elementwise Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _min_scalar_kernel(x_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr):
    """out = minimum(x, scalar), in place."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(x, scalar)
    tl.store(x_ptr + offs, x, mask=mask)


# ---------------------------------------------------------------------------
# Triton implicit-GEMM 2D convolution (groups=1, stride, padding, dilation).
#   X  : (N, C,  H, W)
#   Wt : (M, C, kh, kw)   conv weight
#   b  : (M,)             bias
#   Y  : (N, M, Hout, Wout)
# Each program computes a (BLOCK_H, BLOCK_W) spatial tile for one (n, m).
# ---------------------------------------------------------------------------
@triton.jit
def _conv2d_kernel(X, Wt, b, Y,
                   N, C, H, W, M, KH, KW,
                   Hout, Wout,
                   stride, padding, dilation,
                   BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                   APPLY_RELU: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (M * Hout * Wout)
    rem = pid % (M * Hout * Wout)
    m = rem // (Hout * Wout)
    rem2 = rem % (Hout * Wout)
    ho = rem2 // Wout
    wo = rem2 % Wout

    bh = tl.arange(0, BLOCK_H)
    bw = tl.arange(0, BLOCK_W)
    wm = (wo + bw) < Wout
    hm = (ho + bh) < Hout

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=Y.dtype.element_ty)
    for c in tl.static_range(C):
        for i in tl.static_range(KH):
            for j in tl.static_range(KW):
                ih = (ho + bh) * stride - padding + i * dilation
                iw = (wo + bw) * stride - padding + j * dilation
                valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & wm
                xp = X + (n * C + c) * (H * W) + ih[:, None] * W + iw[None, :]
                x = tl.load(xp, mask=valid, other=0.0)
                wp = Wt + (m * C + c) * (KH * KW) + i * KW + j
                w = tl.load(wp)
                acc += x * w
    bias = tl.load(b + m)
    y = acc + bias
    if APPLY_RELU:
        y = tl.maximum(y, 0.0)
    yp = Y + (n * M + m) * (Hout * Wout) + (ho + bh)[:, None] * Wout + (wo + bw)[None, :]
    tl.store(yp, y, mask=wm & hm)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding)
        self.convs = nn.ModuleList()
        for _ in range(layer_config[0]):
            self.convs.append(nn.Conv2d(out_channels, out_channels, kernel_size,
                                        stride=1, padding=padding))

    def _conv_triton(self, x, conv, apply_relu):
        N, C, H, W = x.shape
        M = conv.out_channels
        KH = KW = conv.kernel_size[0]
        stride = conv.stride[0]
        padding = conv.padding[0]
        dilation = conv.dilation[0]
        Hout = (H + 2 * padding - dilation * (KH - 1) - 1) // stride + 1
        Wout = (W + 2 * padding - dilation * (KW - 1) - 1) // stride + 1

        y = torch.empty((N, M, Hout, Wout), device=x.device, dtype=x.dtype)
        Wt = conv.weight  # (M, C, KH, KW)
        bias = conv.bias if conv.bias is not None else torch.zeros(M, device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 32
        grid = (N * M * Hout * Wout,)
        _conv2d_kernel[grid](x, Wt, bias, y,
                             N, C, H, W, M, KH, KW, Hout, Wout,
                             stride, padding, dilation,
                             BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                             APPLY_RELU=apply_relu)
        return y

    def forward(self, x):
        x = self._conv_triton(x, self.conv0, apply_relu=True)
        for conv in self.convs:
            x = self._conv_triton(x, conv, apply_relu=True)
        # final torch.minimum(x, 0.5) via Triton
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_scalar_kernel[grid](x, n, 0.5, BLOCK_SIZE=BLOCK_SIZE)
        return x
