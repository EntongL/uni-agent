import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, K, repeat,
                                   BLOCK_N: tl.constexpr,
                                   BLOCK_R: tl.constexpr):
    # x is [N, K] row-major (read-only). Reference semantics:
    #   sorted = torch.sort(x, dim=0).values          # [N, K], each column ascending
    #   out    = torch.repeat_interleave(sorted, repeat, dim=0)   # [N*repeat, K]
    # out[n, k] = sorted[n // repeat, k]: each sorted row is repeated `repeat` times.
    # Each program handles one column `col`.
    col = tl.program_id(0)
    idx = tl.arange(0, BLOCK_N)

    col_vals = tl.load(x_ptr + idx * K + col)  # [BLOCK_N]
    sorted_col = tl.sort(col_vals)             # [BLOCK_N], ascending

    # For each sorted row r, write it into output rows [r*repeat, (r+1)*repeat).
    ridx = tl.arange(0, BLOCK_R)
    for r in tl.range(0, N):
        v = tl.sum(tl.where(idx == r, sorted_col, 0.0))  # scalar sorted_col[r]
        n = r * repeat + ridx                             # [BLOCK_R]
        tl.store(out_ptr + n * K + col, v)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        grid = (K,)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, K, repeat,
            BLOCK_N=N,
            BLOCK_R=repeat,
            num_warps=4,
        )
        return out
