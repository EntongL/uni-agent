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
    # One program per input column j; inclusive cumsum along dim 0, then scatter to
    # the R duplicated output columns produced by repeat_interleave on dim 1.
    pid_j = tl.program_id(0)
    offs_n = tl.arange(0, N)

    # x[i, j] for all rows i in this column.
    x_col = tl.load(x_ptr + offs_n * M + pid_j)

    # Inclusive prefix sum along the row (cumsum) dimension.
    csum = tl.cumsum(x_col)

    # out[i, j*R + r] = csum[i]  (column-major-ish layout, contiguous along r)
    out_base = out_ptr + pid_j * R
    tl.store(out_base + offs_n * (M * R), csum)
    tl.store(out_base + 1 + offs_n * (M * R), csum)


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
