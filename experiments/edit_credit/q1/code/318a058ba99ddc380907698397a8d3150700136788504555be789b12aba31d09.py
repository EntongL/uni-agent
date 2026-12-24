import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(
    x_ptr, out_ptr, n_rows, width, rows_per_program, BLOCK: tl.constexpr
):
    row_start = tl.program_id(0) * rows_per_program
    for r in range(row_start, row_start + rows_per_program):
        offs = tl.arange(0, BLOCK)
        mask = offs < width
        row = tl.load(x_ptr + r * width + offs, mask=mask, other=float('-inf'))
        row = row - tl.max(row, axis=0)
        exp = tl.exp(row)
        result = exp / tl.sum(exp, axis=0)
        result = tl.cos(result)
        tl.store(out_ptr + r * width + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        BLOCK = triton.next_power_of_2(width)
        rows_per_program = 1
        grid = (rows // rows_per_program,)
        _softmax_cos_kernel[grid](x, out, rows, width, rows_per_program, BLOCK=BLOCK)
        return out
