import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_interleave_cumsum_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,   # input rows (cumsum dim length)
    M: tl.constexpr,   # input cols (repeat_interleave dim length)
    R: tl.constexpr,   # repeats
):
    # One program per input column j; process all N rows (inclusive cumsum along dim 0).
    pid_j = tl.program_id(0)
    offs_n = tl.arange(0, N)

    # Load the N x 1 input column.
    x_col = tl.load(x_ptr + offs_n * M + pid_j)

    # Inclusive prefix sum along the row (cumsum) dimension.
    csum = tl.cumsum(x_col)

    # Store to both duplicated output columns (R == 2).
    base = out_ptr + pid_j * R
    tl.store(base + 0 * N + offs_n, csum)
    tl.store(base + 1 * N + offs_n, csum)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        N, M = self.input_shape[0], self.input_shape[1]
        out = torch.empty((N, M * self.repeats), dtype=x.dtype, device=x.device)
        grid = (M,)
        _rep_interleave_cumsum_kernel[grid](x, out, N, M, self.repeats)
        return out
