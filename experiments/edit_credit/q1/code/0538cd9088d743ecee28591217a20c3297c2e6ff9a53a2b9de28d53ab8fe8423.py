import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, Y,
                      B, W, O,
                      P1, P2,
                      PV,
                      BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK_W
    cols = col_off + tl.arange(0, BLOCK_W)

    src = cols - P1
    valid = (src >= 0) & (src < W)
    xval = tl.load(X + row * W + src, mask=valid, other=PV)

    yval = tl.cos(xval)
    tl.store(Y + row * O + cols, yval, mask=(cols < O))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding_size = tuple(int(p) for p in padding_size)
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        p1, p2 = self.padding_size
        O = W + p1 + p2
        y = torch.empty((B, O), dtype=x.dtype, device=x.device)

        if O <= 0 or B <= 0:
            return y

        BLOCK_W = 64
        while BLOCK_W < O:
            BLOCK_W *= 2
        grid = (B, triton.cdiv(O, BLOCK_W))
        _pad1d_cos_kernel[grid](
            x, y, B, W, O, p1, p2, self.padding_value,
            BLOCK_W=BLOCK_W,
        )
        return y
