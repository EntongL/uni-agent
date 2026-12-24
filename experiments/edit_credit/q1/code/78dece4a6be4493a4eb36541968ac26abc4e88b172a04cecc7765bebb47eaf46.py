import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, C, HW, BLOCK_SIZE: tl.constexpr):
    pid_nc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    n = pid_nc // C
    c = pid_nc % C
    w = tl.load(weight_ptr + c)
    base = (n * C + c) * HW
    for hw_off in range(0, HW, BLOCK_SIZE):
        offs = hw_off + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        x = tl.load(x_ptr + base + offs, mask=mask)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        weight = self.prelu.weight
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 1024
        grid = (N * C, (HW + BLOCK_SIZE - 1) // BLOCK_SIZE)
        _prelu_sin_kernel[grid](x, weight, out, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
