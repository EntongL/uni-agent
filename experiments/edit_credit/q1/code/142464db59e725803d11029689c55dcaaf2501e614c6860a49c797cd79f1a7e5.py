import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, R, BLOCK_N: tl.constexpr):
    # Each program handles one column j of the input (N columns total).
    # Load the whole column (M elements), sort ascending, then write R
    # interleaved copies into the output (M*R rows, N cols).
    j = tl.program_id(0)
    offs = tl.arange(0, M)
    col = tl.load(x_ptr + offs * N + j)
    # In-place ascending sort of the column.
    col_sorted = tl.sort(col)
    # Output row for input row i is i * R + k for k in [0, R).
    # out[row, j] = col_sorted[i] where row = i * R + k
    # Write all R copies: out_row = offs * R + k
    for k in tl.range(0, R):
        out_row = offs * R + k
        tl.store(out_ptr + out_row * N + j, col_sorted)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        _sort_and_repeat_kernel[(N,)](x, out, M, N, R, BLOCK_N=N)
        return out
