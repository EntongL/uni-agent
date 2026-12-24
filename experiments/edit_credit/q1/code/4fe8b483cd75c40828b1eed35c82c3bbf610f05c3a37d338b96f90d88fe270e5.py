import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Y, H, W, BLOCK_H: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // W
    h = pid_bh % W
    base = b * (H * W) + h * W + pid_w
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    ptr = base + offs * W
    # marker: 1000 at row-start (i=0), 2000 at row-end (i=H-1), else col index
    val = tl.where(offs == 0, 1000.0, tl.where(offs == H - 1, 2000.0, offs.to(tl.float32)))
    tl.store(Y + ptr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _diag_kernel[(B * W, W)](x, y, H, W, BLOCK_H=BLOCK_H)
        return y
