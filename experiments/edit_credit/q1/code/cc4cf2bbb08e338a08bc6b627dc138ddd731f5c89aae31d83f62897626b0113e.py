import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N, REP,
                                    BLOCK_M: tl.constexpr):
    n = tl.program_id(0)

    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < R
    col = tl.load(x_ptr + rows * N + n, mask=row_mask, other=float('inf'))

    # Selection sort along the R dimension (ascending).
    # After selecting index idx, mark that position as used by setting it to inf.
    for k in range(0, R):
        min_val = tl.min(col)
        is_min = (col == min_val)
        idx = tl.min(tl.where(is_min, rows, BLOCK_M))
        val = min_val
        # repeat_interleave: sorted row k repeated REP times
        i = tl.arange(0, BLOCK_M)
        out_rows = k * REP + i
        tl.store(out_ptr + out_rows * N + n, val, mask=i < REP)
        # mark selected position as used
        col = tl.where(rows == idx, float('inf'), col)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        REP = self.repeat_interleave_dimensions
        out = torch.empty((REP * R, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 128
        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, R, N, REP,
            BLOCK_M=BLOCK_M,
        )
        return out
