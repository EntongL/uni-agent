import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_kernel(x_ptr, y_ptr, condition, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.where(x > condition, x, condition)
        tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _roll_kernel(x_ptr, y_ptr, s0, s1, d0, d1, n0,
                 ROWS_PER_PROG: tl.constexpr, TILE_W: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    # out[r, c] = in[(r - s0) % d0, (c - s1) % d1]
    cols = tl.arange(0, TILE_W)
    src_cols = (cols - s1) % d1
    mask_c = cols < d1
    for r in tl.range(pid, n0, npg):
        src_row = ((r - s0) % d0) * d1
        offs = src_row + src_cols
        val = tl.load(x_ptr + offs, mask=mask_c)
        tl.store(y_ptr + r * d1 + cols, val, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        d0, d1 = x.shape
        n_elements = x.numel()
        condition = float(self.condition_tensor)

        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _floor_kernel[grid](x, y, condition, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        s0 = self.shift[0]
        s1 = self.shift[1]
        z = torch.empty_like(x)
        TILE_W = triton.next_power_of_2(d1)
        ROWS_PER_PROG = 4
        grid2 = (256,)
        _roll_kernel[grid2](y, z, s0, s1, d0, d1, d0,
                            ROWS_PER_PROG=ROWS_PER_PROG, TILE_W=TILE_W)
        return z
