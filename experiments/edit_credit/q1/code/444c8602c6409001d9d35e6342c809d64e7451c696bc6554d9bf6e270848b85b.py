import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, Y, W, BLOCK_SIZE: tl.constexpr):
    # X: (C, W) contiguous; Y: (C, W)
    pid = tl.program_id(0)
    w0 = pid * BLOCK_SIZE
    offs = w0 + tl.arange(0, BLOCK_SIZE)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_SIZE), BLOCK_SIZE)
    base = X + offs
    ybase = Y + offs
    mask = offs < W
    for c in range(3):
        ptr = base + c * W
        val = tl.load(ptr, mask=mask)
        v = tl.erf(val)
        tl.store(ybase + c * W, v, mask=mask)


@triton.jit
def _conv1d_bias_kernel(X, W_, B, OUT,
                        N, C, W, OC, M,
                        BLOCK_M: tl.constexpr,
                        BLOCK_O: tl.constexpr,
                        KSIZE: tl.constexpr,
                        STRIDE: tl.constexpr,
                        PAD: tl.constexpr):
    # X: (C, W) contiguous (erf-applied), W_: (OC, C, KSIZE), B: (OC,)
    # OUT: (N, OC, M) contiguous, M = (W + 2*PAD - KSIZE)//STRIDE + 1
    # 2D tile: rows = spatial positions, cols = output channels (BLOCK_O = OC).
    # Only 2D x[:,None]*w[None,:] accumulation is used (broadcast via *), plus
    # scalar-2D and scalar-scalar +. Store uses a 2D pointer tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    n = pid_n

    moffs = m0 + tl.arange(0, BLOCK_M)
    ooffs = tl.arange(0, BLOCK_O)

    m_mask = moffs < M
    o_mask = ooffs < OC
    m2d = moffs[:, None]
    o2d = ooffs[None, :]
    omask2d = m_mask[:, None] & o_mask[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_O), dtype=tl.float32)
    for c in range(C):
        for k in range(KSIZE):
            pos = moffs * STRIDE + k - PAD
            x_mask = m_mask & (pos >= 0) & (pos < W)
            xpos = tl.where(x_mask, pos, 0)
            xptr = X + c * W + xpos
            x = tl.load(xptr, mask=x_mask, other=0.0)
            wptr = W_ + (o2d * C + c) * KSIZE + k
            w = tl.load(wptr, mask=o_mask, other=0.0)
            acc += x[:, None] * w[None, :]

    # per-channel bias: broadcast (1, OC) into the [BLOCK_M, BLOCK_O] tile.
    b = tl.load(B + ooffs, mask=o_mask, other=0.0)
    acc += tl.sum(b)[None, :]

    outptr = OUT + (n * OC + o2d) * M + m2d
    tl.store(outptr, acc, mask=omask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, W = x.shape
        x = x.contiguous()
        erf_x = torch.empty_like(x)

        BLOCK_SIZE = 256
        _erf_kernel[(C * triton.cdiv(W, BLOCK_SIZE),)](
            x, erf_x, W, BLOCK_SIZE=BLOCK_SIZE)

        M = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((B, self.out_channels, M), dtype=x.dtype, device=x.device)

        weight = self.conv1d.weight  # (OC, C, KSIZE)
        bias = self.bias.reshape(-1)  # (OC,)

        BLOCK_M = 64
        BLOCK_O = self.out_channels
        grid = (M // BLOCK_M, B)
        _conv1d_bias_kernel[grid](
            erf_x, weight, bias, out,
            B, C, W, self.out_channels, M,
            BLOCK_M=BLOCK_M, BLOCK_O=BLOCK_O,
            KSIZE=self.kernel_size, STRIDE=self.stride, PAD=self.padding,
        )
        return out
