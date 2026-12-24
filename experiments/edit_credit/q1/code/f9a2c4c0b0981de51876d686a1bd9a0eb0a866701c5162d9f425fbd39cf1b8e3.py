import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, num_elements, hw, in_channels, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for base in range(start, num_elements, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < num_elements
        x = tl.load(x_ptr + offs, mask=mask)
        channel = (offs // hw) % in_channels
        w = tl.load(weight_ptr + channel, mask=mask)
        y = tl.where(x > 0, x, w * x)
        out = tl.sin(y)
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        num_elements = x.numel()
        hw = x.shape[2] * x.shape[3]
        BLOCK = 4096
        grid = (256,)
        _prelu_sin_kernel[grid](
            x, self.prelu.weight, out, num_elements,
            hw, self.in_channels,
            BLOCK=BLOCK,
        )
        return out
