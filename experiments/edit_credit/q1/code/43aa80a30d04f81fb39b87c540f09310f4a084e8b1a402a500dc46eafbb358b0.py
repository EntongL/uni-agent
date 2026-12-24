import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    left, right, top, bottom,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * Hout * Wout
    mask = offs < total

    # decompose flat index into (n, c, h, w)
    w = offs % Wout
    tmp = offs // Wout
    h = tmp % Hout
    tmp = tmp // Hout
    c = tmp % C
    n = tmp // C

    # source coords
    sx = w - left
    sy = h - top
    in_bounds = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)

    # source flat index
    src = ((n * C + c) * H + sy) * W + sx
    # clamp to valid range so masked loads don't read OOB
    src_clamped = tl.where(in_bounds, src, 0)

    val = tl.load(x_ptr + src_clamped, mask=mask & in_bounds, other=0.0)
    val = tl.sigmoid(val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = pad_size
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        N, C, H, W = x.shape
        left, right, top, bottom = self.pad
        Hout = H + top + bottom
        Wout = W + left + right
        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        total = N * C * Hout * Wout
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_sigmoid_kernel[grid](
            x, out,
            N, C, H, W,
            Hout, Wout,
            left, right, top, bottom,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
