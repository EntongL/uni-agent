import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr, rows, dim_len, repeat, BLOCK: tl.constexpr):
    # x is [rows, dim_len]; out is [rows, dim_len*repeat]
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = rows * dim_len
    mask = idx < total
    row = idx // dim_len
    col = idx % dim_len
    val = tl.load(x_ptr + idx, mask=mask)
    for r in tl.static_range(repeat):
        tl.store(out_ptr + row * (dim_len * repeat) + col * repeat + r, val, mask=mask)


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
        BLOCK = 256
        grid = (triton.cdiv(rows * dim_len, BLOCK),)
        _repeat_interleave_kernel[grid](x, x2, rows, dim_len, r, BLOCK=BLOCK)
        out = torch.empty_like(x2)
        grid2 = (triton.cdiv(rows * width, BLOCK),)
        _roll_kernel[grid2](x2, out, rows, width, self.shifts, BLOCK=BLOCK)
        return out.view(x.shape[:d] + (width,) + x.shape[d + 1:])
