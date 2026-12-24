import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr, rows, dim_len, repeat, BLOCK_R: tl.constexpr):
    # x is [rows, dim_len]; out is [rows, dim_len*repeat]
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    col_mask = col < dim_len
    val = tl.load(x_ptr + row * dim_len + col, mask=col_mask)
    r = tl.arange(0, BLOCK_R)
    r_mask = r < repeat
    mask = col_mask[:, None] & r_mask[None, :]
    out_idx = row * (dim_len * repeat) + col[:, None] * repeat + r[None, :]
    tl.store(out_ptr + out_idx, val[:, None], mask=mask)


@triton.jit
def _roll_kernel(x_ptr, out_ptr, rows, width, shift, BLOCK: tl.constexpr):
    # x/out are [rows, width]; roll along the width axis by shift
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = rows * width
    mask = idx < total
    row = idx // width
    col = idx % width
    src_col = (col - shift) % width
    val = tl.load(x_ptr + row * width + src_col, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        r = self.repeats
        d = self.dimensions
        dim_len = x.shape[d]
        width = dim_len * r
        rows = x.numel() // dim_len
        x2 = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        BLOCK_R = 1024
        grid = (rows, triton.cdiv(dim_len, BLOCK_R))
        _repeat_interleave_kernel[grid](x, x2, rows, dim_len, r, BLOCK_R=BLOCK_R)
        out = torch.empty_like(x2)
        grid2 = (triton.cdiv(rows * width, 256),)
        _roll_kernel[grid2](x2, out, rows, width, self.shifts, BLOCK=256)
        return out.view(x.shape[:d] + (width,) + x.shape[d + 1:])
