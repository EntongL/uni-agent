import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(X, OUT,
                      C, H, W, Hout, Wout,
                      pad_top, pad_bottom, pad_left, pad_right,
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
        in_r = row - pad_top
        in_c = col - pad_left
        in_mask = (row >= pad_top) & (row < Hout - pad_bottom) \
                 & (col >= pad_left) & (col < Wout - pad_right)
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
        self.pad_size = tuple(pad_size)
        self.padding_value = padding_value

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        N, C, H, W = x.shape
        Hout = H + pad_top + pad_bottom
        Wout = W + pad_left + pad_right
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        _pad_clamp_kernel[(N, C)](
            x, out,
            C, H, W, Hout, Wout,
            pad_top, pad_bottom, pad_left, pad_right,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=256,
        )
        return out
