import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(X, Y, OUT,
                        HW, TOTAL,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    # x flat index offs -> (c, hw) where c = offs // HW, hw = offs % HW
    hw = offs % HW
    x_val = tl.load(X + offs, mask=mask)
    y_val = tl.load(Y + hw, mask=mask)
    prod = x_val * y_val
    deg2rad = prod * (3.14159265358979323846 / 180.0)
    tl.store(OUT + offs, deg2rad, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        # x shape (N, C, H, W), y shape (N, 1, H, W) broadcast over C
        shape = x.shape
        # flatten leading dims before HW
        HW = int(shape[-1]) * int(shape[-2])
        leading = 1
        for s in shape[:-2]:
            leading *= int(s)
        TOTAL = leading * HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)
        _mul_deg2rad_kernel[grid](x, y, out, HW, TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
