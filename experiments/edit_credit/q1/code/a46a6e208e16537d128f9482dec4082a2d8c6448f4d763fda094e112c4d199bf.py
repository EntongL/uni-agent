import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    X, W, Out,
    HW,
    BLOCK_HW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offs < HW

    base = pid_c * HW + hw_offs
    x_ptrs = X + base
    o_ptrs = Out + base

    t = tl.math.tanh(tl.load(x_ptrs, mask=hw_mask, other=0.0))
    w = tl.load(W + pid_c)

    # PReLU = max(t,0) + w*min(t,0) = (t>=0)*t + (t<0)*w*t
    # Select via two masked stores: positive positions get t, negative get w*t.
    pos_mask = hw_mask & (t >= 0)
    neg_mask = hw_mask & (t < 0)
    tl.store(o_ptrs, t, mask=pos_mask)
    tl.store(o_ptrs, w * t, mask=neg_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.randn(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = 1024
        grid = (C, triton.cdiv(HW, BLOCK_HW))
        _tanh_prelu_kernel[grid](x, self.weight, out, HW,
                                 BLOCK_HW=BLOCK_HW)
        return out
