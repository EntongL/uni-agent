import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr, scaling_factor,
                         B, C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    p = tl.program_id(0)
    b = p // C
    c0 = p % C

    hw_start = c0 * BLOCK_HW
    hw_offs = tl.arange(0, BLOCK_HW)
    mask = hw_offs < HW

    base = b * C * HW + hw_start
    ptrs = x_ptr + base + hw_offs
    x = tl.load(ptrs, mask=mask, other=float("-inf"))
    x_max = tl.max(x)

    out = x * scaling_factor * x_max
    tl.store(out_ptr + base + hw_offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = triton.next_power_of_2(HW)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * BLOCK_C,)
        _max_multiply_kernel[grid](
            x, out, self.scaling_factor,
            B, C, HW,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
