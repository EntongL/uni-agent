import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sig(X, Out, B, HW, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    b = offs // HW
    hw = offs % HW
    src_b = B - 1 - b
    src_flat = src_b * HW + hw
    x = tl.load(X + src_flat, mask=mask)
    y = tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        HW = H * W
        N = B * HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flip_sig[grid](x, out, B, HW, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
