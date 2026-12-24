import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y,
                         B, HW,
                         BLOCK_SIZE: tl.constexpr):
    # Linear over all output elements (B*HW). Map idx -> (b, hw).
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * HW
    mask = idx < total
    b = idx // HW
    hw = idx % HW
    src_b = B - 1 - b
    src_idx = src_b * HW + hw
    x = tl.load(X + src_idx, mask=mask)
    y = tl.sigmoid(x)
    tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        total = B * HW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flip_sigmoid_kernel[(grid,)](x, out, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
