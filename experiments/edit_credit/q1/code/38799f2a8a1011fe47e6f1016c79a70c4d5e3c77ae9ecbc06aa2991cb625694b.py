import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr, scaling_factor,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.arange(0, BLOCK_C)
    c_mask = c0 < C
    bbase = b * C * HW

    # ---- Pass 1: max over channel for every (c, hw) slice ----
    running_max = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    for start in range(0, HW, BLOCK_HW):
        hw = start + tl.arange(0, BLOCK_HW)
        mask = (hw[:, None] < HW) & c_mask[None, :]
        ptrs = x_ptr + bbase + c0[None, :] * HW + hw[:, None]
        tile = tl.load(ptrs, mask=mask, other=float("-inf"))
        running_max = tl.maximum(running_max, tl.max(tile, axis=1))

    # ---- Pass 2: out[c,hw] = x[c,hw] * scaling * max_c x[c,hw] ----
    for start in range(0, HW, BLOCK_HW):
        hw = start + tl.arange(0, BLOCK_HW)
        mask = (hw[:, None] < HW) & c_mask[None, :]
        ptrs = x_ptr + bbase + c0[None, :] * HW + hw[:, None]
        tile = tl.load(ptrs, mask=mask, other=0.0)
        out = tile * scaling_factor * running_max[None, :]
        tl.store(out_ptr + bbase + c0[None, :] * HW + hw[:, None], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 4096
        grid = (B,)
        _max_multiply_kernel[grid](
            x, out, self.scaling_factor,
            C, HW,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
