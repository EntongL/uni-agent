import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M, N,
    REP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid
    rows = tl.arange(0, BLOCK_M)
    mask_m = rows < M
    x = tl.load(x_ptr + rows * N + col, mask=mask_m, other=float('inf'))
    # Sort ascending using tl.sort (1-D vector sort, no big comparison matrix)
    x_sorted = tl.sort(x, descending=False)
    total_out = M * REP
    for out_start in range(0, total_out, BLOCK_OUT):
        out_rows = out_start + tl.arange(0, BLOCK_OUT)
        mask_out = out_rows < total_out
        src_row = out_rows // REP
        # gather x_sorted[src_row] via match (BLOCK_M, BLOCK_OUT)
        match = (rows[:, None] == src_row[None, :]).to(x.dtype)
        vals = tl.sum(x_sorted[:, None] * match, axis=0)  # (BLOCK_OUT,)
        tl.store(out_ptr + out_rows * N + col, vals, mask=mask_out)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        rep = self.repeat_interleave_dimensions
        out = torch.empty((M * rep, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_OUT = 32
        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, REP=rep,
            BLOCK_M=BLOCK_M, BLOCK_OUT=BLOCK_OUT,
        )
        return out
