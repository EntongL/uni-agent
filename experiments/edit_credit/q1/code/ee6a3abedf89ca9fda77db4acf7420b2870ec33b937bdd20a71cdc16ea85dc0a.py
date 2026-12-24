import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(Xp, Op, B, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * HW)
    i = offs // HW
    rem = offs - i * HW
    src_i = (B - 1) - i
    src_off = src_i * HW + rem
    x = tl.load(Xp + src_off, mask=mask)
    y = tl.sigmoid(x)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B = x.shape[0]
        HW = x.numel() // B
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _flip_sigmoid_kernel[grid](x, out, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
