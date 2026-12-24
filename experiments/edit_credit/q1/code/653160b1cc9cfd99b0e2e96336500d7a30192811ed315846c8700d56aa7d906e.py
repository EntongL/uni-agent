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
    CIN: tl.constexpr, COUT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr, BLOCK_KW: tl.constexpr,
):
    """Fused im2col transpose-convolution GEMM for a single batch element.

    out[n, cout, oh, ow] = b[cout] + sum_{cin, kh, kw}
        w[cout, cin, kh, kw] * x[n, cin, oh*sH - pH + kh, ow*sW - pW + kw]

    Grid is (N*cdiv(Cout, BLOCK_N), OUT_H, OUT_W).  Each program owns a block of
    output channels (BLOCK_N) at one spatial location (oh, ow) for one batch
    element and performs a GEMM over the (Cin*3*3) im2col dimension.
    """
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)
    CNB: tl.constexpr = tl.cdiv(COUT, BLOCK_N)
    pid_n = pid_nc // CNB
    pid_cn = pid_nc % CNB

    cout = pid_cn * BLOCK_N + tl.arange(0, BLOCK_N)
    cin = tl.arange(0, CIN)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # Input coordinates for this spatial location, reshaped into the
    # (Cin, KH, KW) im2col layout that matches w[cout, cin, kh, kw].
    ih = pid_oh * sH - pH + kh[:, None, None]
    iw = pid_ow * sW - pW + kw[None, :, None]
    valid = (ih >= 0) & (ih < Hin) & (iw >= 0) & (iw < Win)
    valid = tl.broadcast_to(valid, (CIN, KH, KW))
    xidx = cin[:, None, None] * (Hin * Win) + ih * Win + iw
    xval = tl.load(x_ptr + pid_n * Cin * Hin * Win + xidx, mask=valid, other=0.0)

    widx = (cout[:, None, None, None] * Cin + cin[None, :, None, None]) * (KH * KW) \
        + kh[None, None, :, None] * KW + kw[None, None, None, :]
    wval = tl.load(w_ptr + widx)

    # Accumulate over (cin, kh, kw).
    acc = tl.sum(wval * xval[None, :, :, :], axis=(1, 2, 3))

    bias = tl.load(b_ptr + cout)
    acc += bias[:, None]

    oidx = (pid_n * Cout + cout[:, None]) * (OUT_H * OUT_W) + pid_oh * OUT_W + pid_ow
    tl.store(out_ptr + oidx, acc)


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
        BLOCK_N = 16
        grid = (N * triton.cdiv(Cout, BLOCK_N), OUT_H, OUT_W)
        _deconv_gemm_kernel[grid](
            x, w, b, deconv,
            N, Cin, Cout, Hin, Win,
            KH, KW, sH, sW, pH, pW, opH, opW,
            OUT_H, OUT_W,
            CIN=Cin, COUT=Cout,
            BLOCK_N=BLOCK_N, BLOCK_KH=KH, BLOCK_KW=KW,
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
