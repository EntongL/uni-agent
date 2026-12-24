import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(X, OUT,
                      C, H, W, Hout, Wout,
                      MINV, MAXV, PADV,
                      BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)

    stride_in = H * W
    stride_out = Hout * Wout
    x_base = X + (n * C + c) * stride_in
    out_base = OUT + (n * C + c) * stride_out

    for start in range(0, Hout * Wout, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        row = offs // Wout
        col = offs % Wout
        in_r = row - 1
        in_c = col - 1
        in_mask = (row >= 1) & (row < H) & (col >= 1) & (col < W)
        in_off = in_r * W + in_c
        xv = tl.load(x_base + in_off, mask=in_mask, other=0.0)
        xv = tl.maximum(tl.minimum(xv, MAXV), MINV)
        val = tl.where(in_mask, xv, PADV)
        tl.store(out_base + offs, val, mask=offs < (Hout * Wout))


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        N, C, H, W = x.shape
        Hout = H + pad_top + pad_bottom
        Wout = W + pad_left + pad_right
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (N, C)
        _pad_clamp_kernel[grid](
            x, out,
            C, H, W, Hout, Wout,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
