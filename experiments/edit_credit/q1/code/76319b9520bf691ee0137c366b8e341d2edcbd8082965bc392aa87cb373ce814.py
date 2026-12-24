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
    mask = hw_offs < HW
    base = pid_c * HW + hw_offs

    x = tl.load(X + base, mask=mask, other=0.0)
    # per-channel PReLU slope: a single scalar for this channel pid_c
    w = tl.load(W + pid_c)

    t = tl.math.tanh(x)
    # PReLU: t>0 ? t : w*t
    out = tl.where(t > 0.0, t, w * t)
    tl.store(Out + base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.randn(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, Wd = x.shape
        HW = H * Wd
        BLOCK_HW = 1024
        grid = (C, triton.cdiv(HW, BLOCK_HW))
        _tanh_prelu_kernel[grid](x, self.weight, out, HW,
                                 BLOCK_HW=BLOCK_HW)
        return out
