import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, n_elements, hw, in_channels, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for base in range(start, n_elements, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        channel = (offs // hw) % in_channels
        w = tl.load(weight_ptr + channel, mask=mask, other=0.0)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        hw = x.shape[2] * x.shape[3]
        in_channels = x.shape[1]
        BLOCK_SIZE = 1024
        grid = (256,)
        _prelu_sin_kernel[grid](
            x, self.prelu.weight, out, n_elements, hw, in_channels,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return out
