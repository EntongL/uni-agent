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
    M, K,
    BLOCK_M: tl.constexpr,
):
    """Fused im2col transpose-convolution GEMM over the flat output tensor.

    Y[n, c, oh, ow] = b[c] + sum_{cin, kh, kw}
        w[c, cin, kh, kw] * x[n, cin, oh*sH - pH + kh, ow*sW - pW + kw]

    The (n, c, oh, ow) output is flattened to a row index m and (cin, kh, kw)
    to a column index k.  The im2col gather index into x is recovered from m via
    integer div/mod, so no tl.arange is needed over the channel/kernel dims.
    Grid is (cdiv(M, BLOCK_M),).
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, K)
    m_ok = offs_m < M

    # Decompose flat output index m -> (n, c, oh, ow).
    m2 = offs_m
    n = m2 // (Cout * OUT_H * OUT_W)
    m2 = m2 % (Cout * OUT_H * OUT_W)
    c = m2 // (OUT_H * OUT_W)
    m2 = m2 % (OUT_H * OUT_W)
    oh = m2 // OUT_W
    ow = m2 % OUT_W

    # Decompose flat im2col index k -> (cin, kh, kw).
    k2 = offs_k
    cin = k2 // (KH * KW)
    k2 = k2 % (KH * KW)
    kh = k2 // KW
    kw = k2 % KW

    # Input coordinates for each (m, k) pair.
    ih = oh[:, None] * sH - pH + kh[None, :]
    iw = ow[:, None] * sW - pW + kw[None, :]
    valid = (ih >= 0) & (ih < Hin) & (iw >= 0) & (iw < Win) & m_ok[:, None]
    xidx = n[:, None] * (Cin * Hin * Win) + cin[None, :] * (Hin * Win) + ih * Win + iw
    a = tl.load(x_ptr + xidx, mask=valid, other=0.0)

    # Weight element w[c, cin, kh, kw] for each (m, k) pair.
    widx = c[:, None] * (Cin * KH * KW) + offs_k[None, :]
    bmat = tl.load(w_ptr + widx, mask=m_ok[:, None], other=0.0)

    acc = tl.sum(a * bmat, axis=1)
    bias = tl.load(b_ptr + c, mask=m_ok, other=0.0)
    acc += bias

    tl.store(out_ptr + offs_m, acc, mask=m_ok)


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

        M = N * Cout * OUT_H * OUT_W
        K = Cin * KH * KW
        deconv = torch.empty((N, Cout, OUT_H, OUT_W), device=dev, dtype=dtype)
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _deconv_gemm_kernel[grid](
            x, w, b, deconv,
            N, Cin, Cout, Hin, Win,
            KH, KW, sH, sW, pH, pW, opH, opW,
            OUT_H, OUT_W,
            M, K,
            BLOCK_M=BLOCK_M,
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
