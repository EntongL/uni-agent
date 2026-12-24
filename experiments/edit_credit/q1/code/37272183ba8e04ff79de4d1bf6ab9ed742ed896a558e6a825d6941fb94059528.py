import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr, M, N, repeat,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Each program handles one column j. Load the whole column (M values),
    # sort it ascending, then write each value repeated `repeat` times.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    col = tl.load(x_ptr + rows * N + j, mask=mask, other=float('inf'))
    # Ascending sort of the column.
    col = tl.sort(col)
    # Output position for sorted index i is i * repeat.
    out_rows = rows * repeat
    tl.store(out_ptr + out_rows * N + j, col, mask=out_rows < M * repeat)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * self.repeat_interleave_dimensions, N),
                          device=x.device, dtype=x.dtype)
        BLOCK_M = 128
        grid = (N,)
        _sort_and_repeat_kernel[grid](
            x, out, M, N, self.repeat_interleave_dimensions,
            BLOCK_M=BLOCK_M, BLOCK_N=1,
            num_warps=4,
        )
        return out
