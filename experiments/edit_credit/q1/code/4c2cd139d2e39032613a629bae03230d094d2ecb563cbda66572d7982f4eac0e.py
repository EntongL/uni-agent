import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr, M, N,
    repeat: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one column j. Load the whole column (M values) into
    # a BLOCK_M-wide block, padding the masked lanes with -inf so they sort to
    # the BOTTOM. The M valid values then occupy col[0:M] in ascending order.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    col = tl.load(x_ptr + rows * N + j, mask=mask, other=float('-inf'))
    # Ascending sort of the column; valid values land in positions [0, M).
    col = tl.sort(col)
    # Zero out the masked lanes so the masked gather below never forms
    # (-inf) * 0 = NaN. Only lanes [0, M) carry valid data at this point.
    col = tl.where(mask, col, 0.0)
    # repeat_interleave: sorted value i goes to output rows [i*repeat, (i+1)*repeat).
    r = tl.arange(0, repeat)
    for i in range(0, M):
        sel = (rows == i).to(col.dtype)
        v = tl.sum(col * sel)
        out_rows = i * repeat + r
        tl.store(out_ptr + out_rows * N + j,
                 tl.full([repeat], v, dtype=col.dtype),
                 mask=out_rows < M * repeat)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * self.repeat_interleave_dimensions, N),
                          device=x.device, dtype=x.dtype)
        BLOCK_M = 128
        grid = (N,)
        _sort_and_repeat_kernel[grid](
            x, out, M, N,
            repeat=self.repeat_interleave_dimensions,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        return out
