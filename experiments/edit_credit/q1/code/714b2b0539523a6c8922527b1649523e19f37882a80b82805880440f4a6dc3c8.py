import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, B, HW, C, BLOCK_HW: tl.constexpr):
    # grid over batch and HW tiles; reduce over channels (dim=1)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_HW + tl.arange(0, BLOCK_HW)
    mask = offs < HW
    base = x_ptr + row * C * HW
    acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c in range(C):
        vals = tl.load(base + c * HW + offs, mask=mask, other=float('-inf'))
        vals = tl.math.log2(vals)
        acc = tl.maximum(acc, vals)
    tl.store(out_ptr + row * HW + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        BLOCK_HW = 128
        while BLOCK_HW < HW:
            BLOCK_HW *= 2
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _log2_max_kernel[grid](x, out, B, HW, C, BLOCK_HW=BLOCK_HW)
        return out
