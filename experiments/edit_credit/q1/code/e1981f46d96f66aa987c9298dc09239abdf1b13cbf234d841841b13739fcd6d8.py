import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N,
                                    BLOCK_M: tl.constexpr):
    r = tl.program_id(0)
    n = tl.program_id(1)

    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < R
    col = tl.load(x_ptr + rows * N + n, mask=row_mask, other=float('inf'))

    # Selection sort along the R dimension.
    for k in range(0, R):
        used = rows < k
        masked = tl.where(used, float('inf'), col)
        min_val = tl.min(masked)
        is_min = (masked == min_val) & (~used)
        idx = tl.min(tl.where(is_min, rows, BLOCK_M))
        val = tl.load(x_ptr + idx * N + n)
        out_row = r * R + k * R + idx
        tl.store(out_ptr + out_row * N + n, val)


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
        grid = (self.repeat_interleave_dimensions, N)
        _sort_repeat_interleave_kernel[grid](
            x, out, R, N,
            BLOCK_M=BLOCK_M,
        )
        return out
