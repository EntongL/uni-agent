import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce(x_ptr, mx_ptr, C, C_POW2, HW, BLOCK_HW: tl.constexpr):
    # each program covers a contiguous span of (h,w) positions (HW elements).
    # For every position, reduce max over the channel dim (axis=1).
    hw_start = tl.program_id(0) * BLOCK_HW
    offs_hw = hw_start + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, C_POW2)
    c_mask = c < C

    # 2D index: [c, hw]; element (c, hw) lives at x_ptr + (c * HW + hw)
    offs = c[:, None] * HW + offs_hw[None, :]
    mask = c_mask[:, None]
    x_tile = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    mx = tl.max(x_tile, axis=0)  # [BLOCK_HW]

    tl.store(mx_ptr + offs_hw, mx)


@triton.jit
def _maxmul_kernel(x_ptr, mx_ptr, out_ptr, sf, C, C_POW2, HW, BLOCK_HW: tl.constexpr):
    # output[c, hw] = x[c, hw] * sf * max_over_c(x[*, hw])
    hw_start = tl.program_id(0) * BLOCK_HW
    offs_hw = hw_start + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, C_POW2)
    c_mask = c < C

    offs = c[:, None] * HW + offs_hw[None, :]
    mask = c_mask[:, None]
    x_tile = tl.load(x_ptr + offs, mask=mask, other=0.0)
    mx = tl.load(mx_ptr + offs_hw)  # [BLOCK_HW]
    scale = (sf * mx)[None, :]  # broadcast over c
    out_tile = x_tile * scale
    tl.store(out_ptr + offs, out_tile, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        assert self.dims == 1, "reference reduces over dim 1 (channels)"
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device

        mx = torch.empty((B, HW), device=dev, dtype=x.dtype)
        out = torch.empty_like(x)

        C_POW2 = triton.next_power_of_2(C)
        BLOCK_HW = 1024
        n_blocks = triton.cdiv(HW, BLOCK_HW)
        grid = (B * n_blocks,)
        assert grid[0] <= 65535, f"grid {grid[0]} exceeds 65535 programs"

        _max_reduce[grid](x, mx, C, C_POW2, HW, BLOCK_HW=BLOCK_HW)
        _maxmul_kernel[grid](x, mx, out, float(self.scaling_factor), C, C_POW2, HW, BLOCK_HW=BLOCK_HW)
        return out
