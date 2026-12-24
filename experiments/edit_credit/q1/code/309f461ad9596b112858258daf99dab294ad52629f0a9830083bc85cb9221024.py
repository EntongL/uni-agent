import torch
import triton
import triton.language as tl


@triton.jit
def _sort_column_kernel(
    x_ptr, sorted_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid
    rows = tl.arange(0, BLOCK_M)
    mask_m = rows < M
    x = tl.load(x_ptr + rows * N + col, mask=mask_m, other=float('inf'))
    # Sort ascending via rank matrix (BLOCK_M, BLOCK_M)
    x_i = x[:, None]
    x_j = x[None, :]
    r_i = rows[:, None]
    r_j = rows[None, :]
    rank = tl.sum(((x_i < x_j) | ((x_i == x_j) & (r_j <= r_i))).to(tl.int32), axis=1)
    # rank[i] = rank of element i; sorted[rank[i]] = x[i]
    # scatter: for each i, write x[i] to position rank[i]
    tl.store(sorted_ptr + rank * N + col, x, mask=mask_m)


@triton.jit
def _repeat_interleave_kernel(
    sorted_ptr, out_ptr,
    M, N,
    REP: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid
    total_out = M * REP
    for out_start in range(0, total_out, BLOCK_OUT):
        out_rows = out_start + tl.arange(0, BLOCK_OUT)
        mask_out = out_rows < total_out
        src_row = out_rows // REP
        vals = tl.load(sorted_ptr + src_row * N + col, mask=mask_out, other=0.0)
        tl.store(out_ptr + out_rows * N + col, vals, mask=mask_out)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        rep = self.repeat_interleave_dimensions
        sorted_buf = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M * rep, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_OUT = 32
        _sort_column_kernel[(N,)](
            x, sorted_buf, M, N, BLOCK_M=BLOCK_M,
        )
        _repeat_interleave_kernel[(N,)](
            sorted_buf, out, M, N, REP=rep, BLOCK_OUT=BLOCK_OUT,
        )
        return out
