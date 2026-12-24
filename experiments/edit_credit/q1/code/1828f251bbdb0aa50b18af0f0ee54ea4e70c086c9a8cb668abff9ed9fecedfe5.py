import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, R, COLS,
                        BLOCK: tl.constexpr, R_BLOCK: tl.constexpr, S: tl.constexpr):
    # One program per column. N is a multiple of S. Compute the ascending
    # rank of each element via a 2x2 block rank matrix (each comparison
    # chunk is S x S), then scatter each value into R consecutive rows.
    c = tl.program_id(0)

    # ---- pass 1: load column, compute ranks ----
    rank = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(0, BLOCK, S):
        i_r = i + tl.arange(0, S)
        i_mask = i_r < N
        i_col = tl.load(x_ptr + i_r * COLS + c, mask=i_mask, other=float('inf'))
        for j in range(0, BLOCK, S):
            j_r = j + tl.arange(0, S)
            j_mask = j_r < N
            j_col = tl.load(x_ptr + j_r * COLS + c, mask=j_mask, other=float('inf'))
            less = (i_col[:, None] < j_col[None, :]).to(tl.int32)
            rank += tl.sum(less, axis=1)

    # ---- pass 2: scatter each value into R consecutive output rows ----
    r = tl.arange(0, BLOCK)
    r_mask = r < N
    col = tl.load(x_ptr + r * COLS + c, mask=r_mask, other=0.0)
    k = tl.arange(0, R_BLOCK)
    k_mask = k < R
    out_row = rank[:, None] * R + k[None, :]
    tl.store(out_ptr + out_row * COLS + c, col[:, None],
             mask=r_mask[:, None] & k_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, COLS = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, COLS), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        R_BLOCK = triton.next_power_of_2(R)
        S = BLOCK // 2

        _sort_repeat_kernel[(COLS,)](
            x, out, N, R, COLS,
            BLOCK=BLOCK, R_BLOCK=R_BLOCK, S=S,
        )
        return out
