import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, Y, H, W, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # decompose flat index into outer slice and within-slice (H,W) position
    outer = offs // HW
    within = offs % HW
    k = within // W
    l = within % W
    # source position after torch.roll(shifts=(1,2), dims=(2,3)):
    # src_k = (k - 1) mod H, src_l = (l - 2) mod W
    src_k = (k - 1) % H
    src_l = (l - 2) % W
    src_off = outer * HW + src_k * W + src_l
    val = tl.load(X + src_off).to(tl.float32)
    # tanh(x) = 1 - 2 / (e^{2x} + 1)  (cancellation-free, float32)
    val = 1.0 - 2.0 / (tl.exp(2.0 * val) + 1.0)
    tl.store(Y + offs, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        H = x.shape[-2]
        W = x.shape[-1]
        HW = H * W
        num_outer = x.numel() // HW
        total = num_outer * HW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_tanh_kernel[grid](x, y, H, W, HW, BLOCK_SIZE=BLOCK_SIZE)
        return y
