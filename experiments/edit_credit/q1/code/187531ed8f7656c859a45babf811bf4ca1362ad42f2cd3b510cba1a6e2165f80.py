import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * channels * hw
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in range(channels):
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            vals = tl.load(base + c * hw + offs, mask=mask, other=float('-inf'))
            vals = tl.log2(vals)
            acc = tl.maximum(acc, tl.max(vals))
    tl.store(out_ptr + b, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty((b,), device=x.device, dtype=x.dtype)
        hw = h * w
        BLOCK_HW = 128
        grid = (b,)
        _log2_max_kernel[grid](x, out, c, hw, BLOCK_HW=BLOCK_HW)
        return out
