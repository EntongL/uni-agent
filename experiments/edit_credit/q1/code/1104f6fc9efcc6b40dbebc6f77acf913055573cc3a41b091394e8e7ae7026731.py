import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y,
                         M, H, W,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # flip along dim 0: output row r <- input row (M-1-r)
    src_row = M - 1 - row
    base = X + src_row * H * W
    out_base = Y + row * H * W
    offs = tl.arange(0, BLOCK)
    mask = offs < (H * W)
    x = tl.load(base + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(H * W)
        _flip_sigmoid_kernel[(M,)](x, y, M, H, W, BLOCK=BLOCK)
        return y
