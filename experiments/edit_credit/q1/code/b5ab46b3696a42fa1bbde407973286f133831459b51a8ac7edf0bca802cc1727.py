import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, HW, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * HW
    acc = float('-inf')
    for c in range(C):
        offs = tl.arange(0, BLOCK)
        mask = offs < HW
        vals = tl.load(base + c * HW + offs, mask=mask, other=float('-inf'))
        v = tl.math.log2(vals)
        acc = tl.maximum(acc, tl.max(v, axis=0))
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK = 128
        while BLOCK < HW and BLOCK < 1024:
            BLOCK *= 2
        _log2_max_kernel[(B,)](x, out, HW, C, BLOCK=BLOCK)
        return out
