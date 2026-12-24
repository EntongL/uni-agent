import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(Xp, Yp, HW,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * HW

    # --- pass 1: tanh, online max and exp-sum ---
    mrow = float("-inf")
    ssum = 0.0
    for k in range(0, HW, BLOCK):
        offs = k + tl.arange(0, BLOCK)
        mm = offs < HW
        x = tl.load(Xp + base + offs, mask=mm, other=float("-inf"))
        # tanh(a) = 2*sigmoid(2a) - 1, sigmoid(t) = 1/(1+exp(-t))
        sig = 1.0 / (1.0 + tl.math.exp(-2.0 * x))
        y = 2.0 * sig - 1.0
        mnew = tl.maximum(mrow, tl.max(y, 0))
        ssum = ssum * tl.math.exp(mrow - mnew) + tl.sum(tl.math.exp(y - mnew), 0)
        mrow = mnew

    # --- pass 2: recompute tanh, scale by 1/sum, store ---
    inv = 1.0 / ssum
    for k in range(0, HW, BLOCK):
        offs = k + tl.arange(0, BLOCK)
        mm = offs < HW
        x = tl.load(Xp + base + offs, mask=mm, other=float("-inf"))
        sig = 1.0 / (1.0 + tl.math.exp(-2.0 * x))
        y = 2.0 * sig - 1.0
        out = tl.math.exp(y - mrow) * inv
        out = tl.where(mm, out, 0.0)
        tl.store(Yp + base + offs, out, mask=mm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (N * C,)  # one program per row of HW elements
        _tanh_softmax_kernel[grid](x, out, HW, BLOCK=BLOCK)
        return out
