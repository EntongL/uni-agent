import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    M, N, R,
    BLOCK_M: tl.constexpr,
):
    # grid: (N,)
    # Each program: sort one column, then write repeat_interleave output
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(x_ptr + rows * N + col, mask=mask, other=float('inf'))

    # selection sort along the column
    for i in tl.range(0, M - 1):
        remaining = tl.where(rows >= i, vals, float('inf'))
        min_val = tl.min(remaining)
        is_min = (rows >= i) & (vals == min_val)
        min_idx = tl.min(tl.where(is_min, rows, M))
        val_i = tl.sum(tl.where(rows == i, vals, 0.0))
        val_min = tl.sum(tl.where(rows == min_idx, vals, 0.0))
        vals = tl.where(rows == i, val_min, vals)
        vals = tl.where(rows == min_idx, val_i, vals)

    # repeat_interleave: out[row*R + r, col] = vals[row]
    for r in tl.range(0, R):
        tl.store(out_ptr + (rows * R + r) * N + col, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        _sort_and_repeat_kernel[(N,)](
            x, out, M, N, R, BLOCK_M=BLOCK_M,
        )
        return out


class Model(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x, _ = torch.sort(x, dim=0)
        x = torch.repeat_interleave(x, self.repeat_interleave_dimensions, dim=0)
        return x
