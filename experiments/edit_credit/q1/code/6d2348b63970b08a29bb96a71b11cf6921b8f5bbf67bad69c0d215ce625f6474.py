import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         B, C, HW,
                         BLOCK_C: tl.constexpr,
                         BLOCK_HW: tl.constexpr):
    pid_hw = tl.program_id(0)
    pid_b = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_off = hw_start + tl.arange(0, BLOCK_HW)
    c_off = tl.arange(0, BLOCK_C)

    base = X + (pid_b * C) * HW
    offs = c_off[:, None] * HW + hw_off[None, :]
    mask = (c_off[:, None] < C) & (hw_off[None, :] < HW)

    x = tl.load(base + offs, mask=mask, other=0.0)
    # tanh(x) = 2*sigmoid(2x) - 1 = (e^{2x}-1)/(e^{2x}+1); exp-based form is numerically robust.
    e = tl.exp(2.0 * x)
    y = (e - 1.0) / (e + 1.0)

    # softmax over dim=1 (channel axis), per (b, hw) position.
    m = tl.max(y, axis=0)
    p = tl.exp(y - m)
    s = tl.sum(p, axis=0)
    out = p / s

    tl.store(Out + (pid_b * C) * HW + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 128
        grid = (triton.cdiv(HW, BLOCK_HW), B)
        _tanh_softmax_kernel[grid](x2, out, B, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
