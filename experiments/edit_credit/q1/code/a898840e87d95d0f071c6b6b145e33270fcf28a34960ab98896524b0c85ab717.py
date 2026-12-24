import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    # One program per (batch, hw-position). Reduce over the channels axis.
    pid = tl.program_id(0)
    hw_pos = pid % hw
    b = pid // hw
    base = x_ptr + b * channels * hw + hw_pos
    acc = float('-inf')
    for c in range(channels):
        vals = tl.load(base + c * hw)
        vals = tl.log2(vals)
        acc = max(acc, vals)
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty((b, h, w), device=x.device, dtype=x.dtype)
        hw = h * w
        grid = (b * hw,)
        _log2_max_kernel[grid](x, out, c, hw, BLOCK_HW=32)
        return out
