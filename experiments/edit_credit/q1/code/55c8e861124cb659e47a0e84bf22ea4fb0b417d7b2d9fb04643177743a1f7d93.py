import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         HW,
                         C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Compute softmax(tanh(x)) along dim=1 (channels) of an NCHW tensor.
    # One program handles BLOCK_HW spatial (hw) locations; the channel axis
    # (C, small and contiguous) is the softmax reduction axis.
    pid = tl.program_id(0)
    hw = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW
    c = tl.arange(0, C)

    # 2D [C, BLOCK_HW] load: element (c, hw) lives at c*HW + hw (contiguous in HW).
    xb = X + tl.expand_dims(c * HW, 1) + tl.expand_dims(hw, 0)
    xt = tl.math.tanh(tl.load(xb, mask=tl.expand_dims(hw_mask, 0), other=0.0))

    # Numerically-stable softmax over the channel axis (axis 0).
    m = tl.max(xt, 0)
    e = tl.exp(xt - tl.expand_dims(m, 0))
    s = tl.sum(e, 0)
    out = e / tl.expand_dims(s, 0)

    # Store the per-channel result.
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
