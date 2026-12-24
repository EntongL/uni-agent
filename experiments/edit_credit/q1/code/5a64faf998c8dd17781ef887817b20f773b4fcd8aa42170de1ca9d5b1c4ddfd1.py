import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, R, COLS, BLOCK: tl.constexpr, R_BLOCK: tl.constexpr):
    # One program per column. Sort the column's N values ascending and
    # write each value into R consecutive output rows (repeat_interleave).
    c = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    r_mask = r < N
    col = tl.load(x_ptr + r * COLS + c, mask=r_mask, other=float('inf'))

    # rank[r] = number of elements strictly smaller than col[r]
    less = (col[None, :] < col[:, None]).to(tl.int32)
    rank = tl.sum(less, axis=1)  # [BLOCK]

    k = tl.arange(0, R_BLOCK)  # [R_BLOCK]
    k_mask = k < R
    # 2D so the last (R_BLOCK) dims are compatible for broadcast
    out_row = rank[:, None] * R + k[None, :]  # [BLOCK, R_BLOCK]
    val = col[:, None]  # [BLOCK, 1]
    tl.store(out_ptr + out_row * COLS + c, val,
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

        _sort_repeat_kernel[(COLS,)](
            x, out, N, R, COLS,
            BLOCK=BLOCK, R_BLOCK=R_BLOCK,
        )
        return out
