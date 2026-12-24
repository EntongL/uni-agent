import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         HW, T,
                         C: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_N
    idx = base + tl.arange(0, BLOCK_N)

    # element e = ((b*C + c)*HW + hw); channel c = e // HW (HW is a power of two)
    c = idx // HW
    hw = idx - c * HW

    # 1D contiguous load of this element
    xv = tl.load(X + idx)

    # gather the sibling channels of this element: (c0 + dc)*HW + hw
    offs_dc = tl.arange(0, C)
    sib = (c[:, None] + offs_dc[None, :]) * HW + hw[None, :]
    x_sib = tl.load(X + sib)

    xt = tl.math.tanh(xv)
    xt_sib = tl.math.tanh(x_sib)

    m = tl.max(xt_sib, 1)
    e_sib = tl.exp(xt_sib - m[:, None])
    s = tl.sum(e_sib, 1)
    out = tl.exp(xt - m) / s

    tl.store(Y + idx, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        T = B * C * HW
        y = torch.empty_like(x)
        BLOCK_N = 256
        grid = (triton.cdiv(T, BLOCK_N),)
        _tanh_softmax_kernel[grid](x, y, HW, T, C, BLOCK_N)
        return y
