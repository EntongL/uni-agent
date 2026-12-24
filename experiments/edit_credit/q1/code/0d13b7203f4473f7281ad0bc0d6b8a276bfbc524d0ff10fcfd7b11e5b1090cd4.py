import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, R, COLS, S: tl.constexpr):
    # One program per column. N is a multiple of S. Compute the ascending
    # rank of each element (rank[r] = number of elements strictly smaller),
    # then scatter each value into R consecutive output rows.
    c = tl.program_id(0)

    # ---- pass 1: compute rank for every element via S x S comparisons ----
    rank = tl.zeros((S,), dtype=tl.int32)
    for j in range(0, N, S):
        j_r = j + tl.arange(0, S)
        j_col = tl.load(x_ptr + j_r * COLS + c)
        for i in range(0, N, S):
            i_r = i + tl.arange(0, S)
            i_col = tl.load(x_ptr + i_r * COLS + c)
            less = (i_col[:, None] < j_col[None, :]).to(tl.int32)
            rank += tl.sum(less, axis=1)

    # ---- pass 2: scatter each value into R consecutive output rows ----
    for i in range(0, N, S):
        i_r = i + tl.arange(0, S)
        i_col = tl.load(x_ptr + i_r * COLS + c)
        out_row = rank * R + tl.arange(0, S)
        tl.store(out_ptr + out_row * COLS + c, i_col)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, COLS = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, COLS), dtype=x.dtype, device=x.device)

        # largest power of two dividing N, capped to keep the S x S tile small
        N_div = N
        S = 1
        while N_div % 2 == 0 and S < 16:
            S *= 2
            N_div //= 2

        _sort_repeat_kernel[(COLS,)](
            x, out, N, R, COLS,
            S=S,
        )
        return out
