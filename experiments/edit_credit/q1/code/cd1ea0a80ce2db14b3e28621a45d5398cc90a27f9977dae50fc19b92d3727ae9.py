import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr, dim_len, repeat, BLOCK: tl.constexpr):
    # one program per row; x row is [dim_len], out row is [dim_len*repeat]
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    col_mask = col < dim_len
    val = tl.load(x_ptr + row * dim_len + col, mask=col_mask)
    for r in range(repeat):
        tl.store(out_ptr + row * (dim_len * repeat) + col * repeat + r, val, mask=col_mask)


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
        grid = (rows,)
        _repeat_interleave_kernel[grid](x, x2, dim_len, r, BLOCK=256)
        out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(rows * width, 256),)
        _roll_kernel[grid2](x2, out, rows, width, self.shifts, BLOCK=256)
        shape = list(x.shape)
        shape[d] = width
        return out.reshape(shape)
