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
    base = pid_c * HW + hw_offs

    x = tl.load(X + base)
    w = tl.load(W + pid_c)

    # tanh(x) computed once as a pure scalar (no elementwise select).
    t = tl.math.tanh(x)
    # PReLU(t, w) = max(t,0) + w*min(t,0). Single fused add, no branch/mask/where.
    out = tl.maximum(t, 0.0) + w * tl.minimum(t, 0.0)
    tl.store(Out + base, out)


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
