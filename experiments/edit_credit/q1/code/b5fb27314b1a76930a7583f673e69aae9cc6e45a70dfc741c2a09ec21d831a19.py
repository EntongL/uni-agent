import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    stride, padding, dilation,
    L, Wout,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    offs_l = l0 + tl.arange(0, BLOCK_L)
    lmask = offs_l < L

    # spatial output coords: l = oy*Wout + ox
    oy = offs_l // Wout
    ox = offs_l % Wout

    # input base coords (before kernel offset)
    iy0 = oy * stride - padding
    ix0 = ox * stride - padding

    # flat kernel index over (KH*KW)
    offs_k = tl.arange(0, KH * KW)
    ky = offs_k // KW
    kx = offs_k % KW

    # gather x[n, c, iy, ix] -> shape (BLOCK_L, KH*KW)
    iy = iy0[:, None] + (ky[None, :] * dilation)
    ix = ix0[:, None] + (kx[None, :] * dilation)

    # bounds mask: out-of-range input coords are padded with 0 by unfold
    bmask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    bmask = bmask & lmask[:, None]

    xbase = x_ptr + pid_n * (C * H * W) + pid_c * (H * W)
    vals = tl.load(xbase + iy * W + ix, mask=bmask, other=0.0)

    # tanh (tanh(0)=0 for padded positions)
    vals = tl.math.tanh(vals)

    # out[n, c*KH*KW + k, l]; vals shape (BLOCK_L, KH*KW)
    r = pid_c * (KH * KW) + offs_k  # (KH*KW,)
    outbase = out_ptr + pid_n * (C * KH * KW * L)
    out_off = offs_l[:, None] + r[None, :] * L
    tl.store(outbase + out_off, vals, mask=lmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kh = kw = self.kernel_size
        s = self.stride
        p = self.padding
        d = self.dilation
        Hout = (H + 2 * p - d * (kh - 1) - 1) // s + 1
        Wout = (W + 2 * p - d * (kw - 1) - 1) // s + 1
        L = Hout * Wout

        out = torch.empty((N, C * kh * kw, L), device=x.device, dtype=x.dtype)

        BLOCK_L = 16
        grid = (N, C, triton.cdiv(L, BLOCK_L))
        _tanh_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            s, p, d,
            L, Wout,
            KH=kh, KW=kw,
            BLOCK_L=BLOCK_L,
        )
        return out
