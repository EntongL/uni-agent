import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         HW,
                         C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # One program per flattened HW location. Softmax runs along the (small,
    # contiguous) channel axis dim=1 of shape [B, C, HW].
    pid = tl.program_id(0)
    hw = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW
    c = tl.arange(0, C)

    # 2D load [C, BLOCK_HW] (read-only, contiguous in HW within each channel).
    xb = X + (c * HW)[:, None] + hw[None, :]
    xt = tl.math.tanh(tl.load(xb, mask=hw_mask[None, :], other=0.0))

    # Stable softmax along the channel axis (axis 0).
    m = tl.max(xt, 0)
    e = tl.exp(xt - m[None, :])
    s = tl.sum(e, 0)
    out = e / s[None, :]

    # 1D contiguous store per channel: address c*HW + hw, masked lanes excluded.
    tl.store(Y + c * HW + hw, out, mask=hw_mask)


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
