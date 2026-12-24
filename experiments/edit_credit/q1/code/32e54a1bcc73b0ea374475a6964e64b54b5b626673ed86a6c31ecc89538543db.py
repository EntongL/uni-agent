import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw,
    stride, padding, dilation,
    L,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    offs_l = l0 + tl.arange(0, BLOCK_L)
    lmask = offs_l < L

    # spatial output coords
    oy = offs_l // kw
    ox = offs_l % kw

    # input base coords (before kernel offset)
    iy0 = oy * stride - padding
    ix0 = ox * stride - padding

    # kernel offsets
    offs_ky = tl.arange(0, kh)
    offs_kx = tl.arange(0, kw)
    iy = iy0[:, None] + (offs_ky[None, :] * dilation)
    ix = ix0[:, None] + (offs_kx[None, :] * dilation)

    # gather x[n, c, iy, ix] -> shape (BLOCK_L, kh*kw)
    xbase = x_ptr + pid_n * (C * H * W) + pid_c * (H * W)
    vals = tl.load(xbase + iy * W + ix, mask=lmask[:, None], other=0.0)

    # tanh
    vals = tl.math.tanh(vals)

    # out[n, c*kh*kw + ky*kw + kx, l]
    # row index r = c*kh*kw + ky*kw + kx
    r = pid_c * (kh * kw) + (offs_ky * kw + offs_kx)  # (kh*kw,)
    r = r[None, :]  # (1, kh*kw)

    outbase = out_ptr + pid_n * (C * kh * kw * L)
    # out offset = r * L + l
    out_off = r * L + offs_l[None, :]
    tl.store(outbase + out_off, vals, mask=lmask[None, :])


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
            kh, kw,
            s, p, d,
            L,
            BLOCK_L=BLOCK_L,
        )
        return out
