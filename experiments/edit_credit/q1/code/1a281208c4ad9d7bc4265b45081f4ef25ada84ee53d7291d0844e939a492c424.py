import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N, M,
                                    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    r = tl.program_id(0)
    n_off = tl.program_id(1) * BLOCK_N
    n_idx = n_off + tl.arange(0, BLOCK_N)
    n_mask = n_idx < N

    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < R
    col = tl.load(x_ptr + rows * N + n_idx, mask=row_mask & n_mask, other=float('inf'))

    # Selection sort: repeatedly pick argmin of the remaining (masked) column.
    # For each output position k, find the row index of the k-th smallest value.
    for k in range(0, R):
        # mask out rows already used (rows < k in selection order)
        used = rows < k
        masked = tl.where(used, float('inf'), col)
        # argmin index
        min_val = tl.min(masked)
        # index of first occurrence of min_val
        is_min = (masked == min_val) & (~used)
        idx = tl.min(tl.where(is_min, rows, BLOCK_M))
        # write to output: row = r*R + k*R + idx
        val = tl.load(x_ptr + idx * N + n_idx, mask=n_mask, other=0.0)
        out_row = r * R + k * R + idx
        tl.store(out_ptr + out_row * N + n_idx, val, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((self.repeat_interleave_dimensions * R, N),
                          dtype=x.dtype, device=x.device)
        BLOCK_M = 128
        BLOCK_N = 64
        grid = (self.repeat_interleave_dimensions, triton.cdiv(N, BLOCK_N))
        _sort_repeat_interleave_kernel[grid](
            x, out, R, N, N,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
