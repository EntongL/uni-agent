import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, channels, hw, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * channels * hw
    acc = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    for c in range(channels):
        offs = tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(base + c * hw + offs, mask=mask, other=float('-inf'))
        logv = tl.log2(vals.to(tl.float32))
        acc = tl.maximum(acc, logv)
    out = tl.max(acc, axis=0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        channels = shape[1]
        hw = 1
        for d in shape[2:]:
            hw *= d
        out = torch.empty((batch,), device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(hw)
        _log2_max_kernel[(batch,)](x, out, channels, hw, BLOCK=BLOCK)
        return out
