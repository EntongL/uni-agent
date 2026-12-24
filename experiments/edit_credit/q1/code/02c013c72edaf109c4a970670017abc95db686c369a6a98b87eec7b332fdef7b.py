import torch
import triton
import triton.language as tl


@triton.jit
def _sort_dim0_kernel(x_ptr, out_ptr, N, COLS, BLOCK_N: tl.constexpr):
    # x is [N, COLS]; sort each column (dim 0) ascending
    col = tl.program_id(0)
    # gather column
    idx = tl.arange(0, BLOCK_N)
    mask = idx < N
    vals = tl.load(x_ptr + idx * COLS + col, mask=mask, other=float('inf'))
    # sort the vector
    vals = tl.sort(vals)
    tl.store(out_ptr + idx * COLS + col, vals, mask=mask)


@triton.jit
def _repeat_interleave_kernel(sorted_ptr, out_ptr, N, COLS, R, BLOCK_N: tl.constexpr):
    # output row = sorted_row * R + r for r in [0, R)
    out_row = tl.program_id(0)
    src_row = out_row // R
    col = tl.program_id(1)
    col_off = col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col_off < COLS
    vals = tl.load(sorted_ptr + src_row * COLS + col_off, mask=mask)
    tl.store(out_ptr + out_row * COLS + col_off, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, COLS = x.shape
        R = self.repeat_interleave_dimensions
        sorted_x = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _sort_dim0_kernel[(COLS,)](x, sorted_x, N, COLS, BLOCK_N=BLOCK_N)
        out = torch.empty((N * R, COLS), device=x.device, dtype=x.dtype)
        BLOCK_C = 128
        grid = (N * R, triton.cdiv(COLS, BLOCK_C))
        _repeat_interleave_kernel[grid](sorted_x, out, N, COLS, R, BLOCK_N=BLOCK_C)
        return out
