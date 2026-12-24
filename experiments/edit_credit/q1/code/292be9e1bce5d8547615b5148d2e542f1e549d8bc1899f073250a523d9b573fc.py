import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_gemm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, Cin, Cout, Hin, Win,
    KH, KW, sH, sW, pH, pW, opH, opW,
    OUT_H, OUT_W,
    CIN: tl.constexpr, KHW: tl.constexpr,
):
    """Fused im2col transpose-convolution for a single (batch, channel, pixel).

    out[n, c, oh, ow] = b[c] + sum_{cin, kh, kw}
        w[c, cin, kh, kw] * x[n, cin, oh*sH - pH + kh, ow*sW - pW + kw]

    Each program handles one (n, c, oh, ow) and accumulates over the
    (Cin, KH, KW) im2col dimension with a reduction loop.  tl.arange is only used
    over constexpr dimensions (the 3x3 window and the input channels).
    Grid is (N, Cout, OUT_H, OUT_W) folded to 3 axes: (N*Cout, OUT_H, OUT_W).
    """
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)
    CNB: tl.constexpr = tl.cdiv(Cout, 1)  # one output channel per program
    pid_n = pid_nc // CNB
    c = pid_nc % CNB

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)
    kx = tl.arange(0, KHW)
    khc = kx // KW
    kwc = kx % KW

    # 3x3 input window coordinates for this pixel.
    ih = pid_oh * sH - pH + khc
    iw = pid_ow * sW - pW + kwc
    win_valid = (ih >= 0) & (ih < Hin) & (iw >= 0) & (iw < Win)

    # 3x3 weight slice w[c, :, kh, kw] (KHW,) contiguous.
    w = tl.load(w_ptr + c * Cin * KHW + kx)

    acc = 0.0
    for cin in tl.static_range(CIN):
        base = (pid_n * Cin + cin) * (Hin * Win)
        x = tl.load(x_ptr + base + ih * Win + iw, mask=win_valid, other=0.0)
        acc += tl.sum(x * w)

    acc += tl.load(b_ptr + c)
    tl.store(out_ptr + (pid_n * Cout + c) * (OUT_H * OUT_W) + pid_oh * OUT_W + pid_ow, acc)


@triton.jit
def _relu_maxpool_kernel(
    x_ptr, out_ptr,
    H, W, POOL_H, POOL_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    """Fused ReLU + 2x2 max-pool over a single (channel, image) plane.

    ReLU and max-pool are both elementwise/separable and commute, so the pool
    output is max(relu(4x4-neighbourhood)) == relu(max(4x4-neighbourhood)).
    """
    pid_c = tl.program_id(0)
    pid_ph = tl.program_id(1)
    pid_pw = tl.program_id(2)

    offs_h = pid_ph * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_pw * BLOCK_W + tl.arange(0, BLOCK_W)
    valid = (offs_h[:, None] < POOL_H) & (offs_w[None, :] < POOL_W)

    base = pid_c * H * W
    top_left = base + (2 * offs_h[:, None]) * W + (2 * offs_w[None, :])
    a = tl.load(x_ptr + top_left, mask=valid, other=float("-inf"))
    b = tl.load(x_ptr + top_left + 1, mask=valid, other=float("-inf"))
    c = tl.load(x_ptr + top_left + W, mask=valid, other=float("-inf"))
    d = tl.load(x_ptr + top_left + W + 1, mask=valid, other=float("-inf"))

    m = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    m = tl.maximum(m, 0.0)  # ReLU

    oidx = pid_c * POOL_H * POOL_W + offs_h[:, None] * POOL_W + offs_w[None, :]
    tl.store(out_ptr + oidx, m, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        N, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        KH = KW = self.kernel_size
        sH = sW = self.stride
        pH = pW = self.padding
        opH = opW = self.output_padding

        OUT_H = (Hin - 1) * sH - 2 * pH + opH + KH
        OUT_W = (Win - 1) * sW - 2 * pW + opW + KW
        POOL_H = OUT_H // 2
        POOL_W = OUT_W // 2

        dev = x.device
        dtype = x.dtype
        w = self.deconv.weight.to(dtype=dtype)
        b = self.deconv.bias.to(dtype=dtype)

        deconv = torch.empty((N, Cout, OUT_H, OUT_W), device=dev, dtype=dtype)
        grid = (N * Cout, OUT_H, OUT_W)
        _deconv_gemm_kernel[grid](
            x, w, b, deconv,
            N, Cin, Cout, Hin, Win,
            KH, KW, sH, sW, pH, pW, opH, opW,
            OUT_H, OUT_W,
            CIN=Cin, KHW=KH * KW,
        )

        out = torch.empty((N, Cout, POOL_H, POOL_W), device=dev, dtype=dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid2 = (N * Cout, triton.cdiv(POOL_H, BLOCK_H), triton.cdiv(POOL_W, BLOCK_W))
        _relu_maxpool_kernel[grid2](
            deconv, out,
            OUT_H, OUT_W, POOL_H, POOL_W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
