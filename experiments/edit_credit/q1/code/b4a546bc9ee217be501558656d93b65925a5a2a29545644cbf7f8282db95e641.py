import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr, scaling_factor,
                         HW: tl.constexpr,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.arange(0, BLOCK_C)
    bbase = b * HW * BLOCK_C

    # ---- Pass 1: max over channel for every hw slice ----
    running_max = tl.zeros((BLOCK_HW,), dtype=tl.float32) - float("inf")
    for start in range(0, HW, BLOCK_HW):
        hw = start + tl.arange(0, BLOCK_HW)
        ptrs = x_ptr + bbase + c0[:, None] * HW + hw[None, :]
        tile = tl.load(ptrs)
        cm = tl.max(tile, axis=1)  # shape (BLOCK_HW,)
        running_max = tl.maximum(running_max, cm)

    # ---- Pass 2: out[c,hw] = x[c,hw] * scaling * max_c x[c,hw] ----
    for start in range(0, HW, BLOCK_HW):
        hw = start + tl.arange(0, BLOCK_HW)
        ptrs = x_ptr + bbase + c0[:, None] * HW + hw[None, :]
        tile = tl.load(ptrs)
        out = tile * scaling_factor * running_max[None, :]
        tl.store(out_ptr + bbase + c0[:, None] * HW + hw[None, :], out)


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
            HW,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
            num_warps=16,
        )
        return out
