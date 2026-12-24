import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = numel
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        # channel index within [0, num_parameters)
        ch = (idx // (tl.cdiv(total, 1) * 0 + tl.cdiv(total, tl.cdiv(total, 1))))  # placeholder
        # compute channel: shape is (batch, channels, height, width)
        # channels = 3, hw = height*width
        # We pass channels and hw as constants via BLOCK trick; instead compute from numel.
        # Simpler: pass channels as a runtime arg.
        w = tl.load(weight_ptr + ch, mask=mask)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(out_ptr + idx, y, mask=mask)


@triton.jit
def _prelu_sin_kernel2(x_ptr, weight_ptr, out_ptr, numel, channels, hw, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = numel
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        ch = (idx // hw) % channels
        w = tl.load(weight_ptr + ch, mask=mask)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.in_channels = in_channels
        self.numel_hw = 256 * 256

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        hw = x.shape[2] * x.shape[3]
        channels = x.shape[1]
        grid = (256,)
        _prelu_sin_kernel2[grid](
            x, self.prelu.weight, out, numel, channels, hw, BLOCK=4096,
        )
        return out
