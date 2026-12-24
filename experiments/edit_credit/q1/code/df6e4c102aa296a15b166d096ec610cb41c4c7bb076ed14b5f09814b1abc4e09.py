import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(
    x_ptr,
    y_ptr,
    B,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes the reversed-batch row block; each program covers HW elements
    # of one reversed source batch row, written contiguously to output row pid.
    src_b = B - 1 - pid
    row_off = src_b * HW
    offs = tl.arange(0, BLOCK_SIZE)
    base = row_off + offs
    mask = offs < HW
    x = tl.load(x_ptr + base, mask=mask)
    x = tl.sigmoid(x)
    dst = pid * HW + offs
    tl.store(y_ptr + dst, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _flip_sigmoid_kernel[(B,)](x, out, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
