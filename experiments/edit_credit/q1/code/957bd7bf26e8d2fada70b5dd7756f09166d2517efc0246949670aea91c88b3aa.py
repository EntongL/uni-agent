import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, channels, hw, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    pid1 = tl.program_id(1)
    pos = pid1 * BLOCK + tl.arange(0, BLOCK)
    mask = pos < hw
    base = x_ptr + b * channels * hw
    out_base = out_ptr + b * hw
    for c in range(channels):
        vals = tl.load(base + c * hw + pos, mask=mask, other=float('-inf'))
        vals = tl.log2(vals)
        if pid1 == 0:
            acc = vals
        else:
            acc = tl.load(out_base + pos, mask=mask, other=float('-inf'))
            acc = tl.maximum(acc, vals)
        tl.store(out_base + pos, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty((b, h, w), device=x.device, dtype=x.dtype)
        hw = h * w
        BLOCK = 256
        nblocks = (hw + BLOCK - 1) // BLOCK
        grid = (b, nblocks)
        _log2_max_kernel[grid](x, out, c, hw, BLOCK=BLOCK)
        return out
