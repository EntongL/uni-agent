import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    # each program handles one batch element (row)
    row = tl.program_id(0)
    base = x_ptr + row * C * HW
    acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c in range(C):
        offs = tl.arange(0, BLOCK_HW)
        vals = tl.load(base + c * HW + offs)
        vals = tl.math.log2(vals)
        acc = tl.maximum(acc, vals)
    out = tl.max(acc, axis=0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK_HW = 128
        while BLOCK_HW < HW:
            BLOCK_HW *= 2
        _log2_max_kernel[(B,)](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
