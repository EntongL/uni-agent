import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, OUT, C, HW, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * C * HW + c * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask)
    x = tl.math.tanh(x)
    w = tl.load(W + c)
    res = tl.where(x > 0.0, x, x * w)
    tl.store(OUT + base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B, C)
        _tanh_prelu_kernel[grid](x, self.prelu.weight, out, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
