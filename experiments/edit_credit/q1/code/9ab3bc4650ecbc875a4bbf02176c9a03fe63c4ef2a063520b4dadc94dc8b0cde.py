import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, R, COLS, S: tl.constexpr):
    # One program per column. N is a multiple of S.
    # rank[j] = number of elements strictly smaller than element j (ascending rank).
    # Each i-chunk contributes (i_col < j_ref), where j_ref = the first element of
    # the current j-block; summing over the i-axis yields the first row of the
    # S x S comparison (the counts for j's block).
    c = tl.program_id(0)
    j_r = tl.arange(0, S)
    j_col = tl.load(x_ptr + j_r * COLS + c)
    j_ref = tl.load(x_ptr + c)
    rank = tl.zeros((S,), dtype=tl.int32)
    for i in range(0, N, S):
        i_r = i + tl.arange(0, S)
        i_col = tl.load(x_ptr + i_r * COLS + c)
        rank += tl.sum((i_col[:, None] < j_ref[None, :]).to(tl.int32), axis=0)
    out_row = rank * R + j_r
    tl.store(out_ptr + out_row * COLS + c, j_col)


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
