import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr, scaling_factor, C, HW,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    base = b * C * HW + h * HW
    c0 = tl.arange(0, C)

    # compute max over channel dimension for each (b, h, w)
    x_val = tl.load(x_ptr + base + c0 * HW + w)
    x_max = tl.max(x_val)

    # multiply by scaling factor then by x_max, store back
    out = x_val * scaling_factor * x_max
    tl.store(out_ptr + base + c0 * HW + w, out)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        grid = (B, H, W)
        _max_multiply_kernel[grid](
            x, out, self.scaling_factor, C, HW,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
