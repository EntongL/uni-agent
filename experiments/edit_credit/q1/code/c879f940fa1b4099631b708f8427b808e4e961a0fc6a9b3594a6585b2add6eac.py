import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         B, HW,
                         C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    offs_hw = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    offs_c = tl.arange(0, C)
    mask = offs_hw < HW

    # gather shape [C, BLOCK_HW]
    ptr = X + (offs_c[:, None] * HW + offs_hw[None, :])
    x = tl.load(ptr, mask=mask[None, :])

    xt = tl.math.tanh(x)
    m = tl.max(xt, 0)
    e = tl.exp(xt - m[None, :])
    s = tl.sum(e, 0)
    out = e / s[None, :]

    tl.store(Y + (offs_c[:, None] * HW + offs_hw[None, :]), out, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        y = torch.empty_like(x)
        BLOCK_HW = 128
        grid = (triton.cdiv(HW, BLOCK_HW),)
        _tanh_softmax_kernel[grid](x, y, B, HW, C, BLOCK_HW)
        return y
