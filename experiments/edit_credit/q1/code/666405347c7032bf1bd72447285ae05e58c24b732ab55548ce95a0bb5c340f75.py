import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_maximum_scale_kernel(X, Out, SF, H, W,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    plane = tl.program_id(1)
    base = plane * (H * W) + row * W
    col0 = tl.program_id(2) * BLOCK_SIZE
    cols = col0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < W
    x = tl.load(X + base + cols, mask=mask)
    tril_x = tl.where(cols <= row, x, 0.0)
    m = tl.maximum(x, tril_x)
    tl.store(Out + base + cols, m * SF, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        B = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        SF = float(self.scaling_factor)
        BLOCK_SIZE = 256
        nw = triton.cdiv(W, BLOCK_SIZE)
        grid = (H, B * C, nw)
        _tril_maximum_scale_kernel[grid](x, out, SF, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
