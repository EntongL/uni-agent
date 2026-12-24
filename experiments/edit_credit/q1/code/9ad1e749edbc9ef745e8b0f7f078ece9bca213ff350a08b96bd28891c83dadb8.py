import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, Y, W, O, P1, PV, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_W
    cols = c0 + tl.arange(0, BLOCK_W)
    src = cols - P1
    valid = (src >= 0) & (src < W)
    xval = tl.load(X + row * W + src, mask=valid, other=PV)
    yval = tl.cos(xval)
    tl.store(Y + row * O + cols, yval, mask=(cols < O))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        p1 = padding_size[0]
        p2 = padding_size[1]
        self.p1 = int(p1)
        self.p2 = int(p2)
        self.pv = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        O = W + self.p1 + self.p2
        y = torch.empty((B, O), dtype=x.dtype, device=x.device)
        BLOCK_W = 1 << 10
        grid = (B, 1)
        _pad1d_cos_kernel[grid](x, y, W, O, self.p1, self.pv, BLOCK_W=BLOCK_W)
        return y
