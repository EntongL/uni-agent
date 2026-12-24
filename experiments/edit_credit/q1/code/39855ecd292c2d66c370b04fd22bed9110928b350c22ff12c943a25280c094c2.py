import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(
    x_ptr,
    y_ptr,
    W,      # input width (in columns)
    P1,     # left pad
    P2,     # right pad
    PADVAL,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    off = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = off - P1
    valid = (off >= 0) & (off < W + P1 + P2) & (col >= 0) & (col < W)
    vals = tl.where(valid, tl.load(x_ptr + row * W + col, mask=valid, other=0.0), PADVAL)
    out = tl.cos(vals)
    tl.store(y_ptr + row * (W + P1 + P2) + off, out, mask=(off < W + P1 + P2))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.p1 = int(padding_size[0])
        self.p2 = int(padding_size[1])
        self.padval = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        out_w = W + self.p1 + self.p2
        out = torch.empty((B, out_w), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(out_w, BLOCK_SIZE))
        _pad1d_cos_kernel[grid](
            x, out, W, self.p1, self.p2, self.padval, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
