import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, out_ptr, scaling_factor,
                    B, C, H, W,
                    BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    HW = H * W
    off_hw = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = off_hw < HW

    # row offset for this (b, c, h, w) tile, c varying fastest within the row
    row_off = pid_b * C * HW + pid_c * HW + off_hw

    # per-row max over the C channel positions for each (b, h, w)
    m = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C):
        val = tl.load(x_ptr + row_off + c * HW, mask=mask_hw, other=float("-inf"))
        m = tl.maximum(m, val)

    x = tl.load(x_ptr + row_off, mask=mask_hw, other=0.0)
    out = (x * scaling_factor) * m
    tl.store(out_ptr + row_off, out, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 256
        out = torch.empty_like(x)
        grid = (B, C, triton.cdiv(HW, BLOCK_SIZE))
        _max_mul_kernel[grid](x, out, self.scaling_factor,
                              B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
