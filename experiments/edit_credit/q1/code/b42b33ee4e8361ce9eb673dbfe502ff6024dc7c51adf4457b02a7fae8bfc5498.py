import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, channels, hw, block_hw: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * (channels * hw)
    acc = tl.full((block_hw,), float('-inf'), dtype=tl.float32)
    for c in range(channels):
        offs = tl.arange(0, block_hw)
        mask = offs < hw
        vals = tl.load(base + c * hw + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.math.log2(vals))
    tl.store(out_ptr + row, tl.max(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        block_hw = triton.next_power_of_2(hw)
        _log2_max_kernel[(batch,)](
            x, out, channels, hw, block_hw=block_hw, num_warps=4
        )
        return out
