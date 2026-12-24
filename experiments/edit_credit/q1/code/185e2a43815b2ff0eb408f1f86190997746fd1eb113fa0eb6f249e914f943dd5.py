import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         HW,
                         C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hw = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW
    c = tl.arange(0, C)

    # 2D load [C, BLOCK_HW]: element (c, hw) at c*HW + hw (contiguous in HW).
    xb = X + tl.expand_dims(c * HW, 1) + tl.expand_dims(hw, 0)
    xt = tl.math.tanh(tl.load(xb, mask=tl.expand_dims(hw_mask, 0), other=0.0))

    # Stable softmax along the channel axis (axis 0).
    m = tl.max(xt, 0)
    e = tl.exp(xt - tl.expand_dims(m, 0))
    s = tl.sum(e, 0)
    out = e / tl.expand_dims(s, 0)

    # 2D store [C, BLOCK_HW] (mirrors the load).
    yb = Y + tl.expand_dims(c * HW, 1) + tl.expand_dims(hw, 0)
    tl.store(yb, out, mask=tl.expand_dims(hw_mask, 0))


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
        _tanh_softmax_kernel[grid](x, y, HW, C, BLOCK_HW)
        return y
