import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    X, W, Out,
    C, HW,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    x_ptrs = X + c_offs[:, None] * HW + hw_offs[None, :]
    w_ptrs = W + c_offs
    o_ptrs = Out + c_offs[:, None] * HW + hw_offs[None, :]

    x = tl.load(x_ptrs)
    w = tl.load(w_ptrs)
    t = tl.math.tanh(x)
    out = tl.where(t > 0, t, w[:, None] * t)
    tl.store(o_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.randn(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_C = 4
        BLOCK_HW = 1024
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(HW, BLOCK_HW))
        _tanh_prelu_kernel[grid](x, self.weight, out, C, HW,
                                 BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
