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
    for k in range(0, R):
        used = rows < k
        masked = tl.where(used, float('inf'), col)
        min_val = tl.min(masked)
        is_min = (masked == min_val) & (~used)
        idx = tl.min(tl.where(is_min, rows, BLOCK_M))
        val = tl.load(x_ptr + idx * N + n)
        # repeat_interleave: each sorted row k is repeated REP times
        # out row = k*REP + i, for i in [0, REP)
        i = tl.arange(0, BLOCK_M)
        out_rows = k * REP + i
        tl.store(out_ptr + out_rows * N + n, val, mask=i < REP)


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
