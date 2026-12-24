import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_col_kernel(
    X, Y, OUT,
    M, N,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one column (of length M) and sums
    # (X[i, j] == Y[i, j]) over the M rows.
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for start in range(0, M, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        mask = offs < M
        x = tl.load(X + offs * N + col, mask=mask)
        y = tl.load(Y + offs * N + col, mask=mask)
        eq = (x == y).to(tl.int32)
        acc += tl.where(mask, eq, 0)
    tl.store(OUT + col, tl.sum(acc, axis=0))


@triton.jit
def _eq_sum_row_kernel(
    X, Y, OUT,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # Fallback: one program per row, loop over columns.
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask=mask)
        y = tl.load(Y + row * N + offs, mask=mask)
        eq = (x == y).to(tl.int32)
        acc += tl.where(mask, eq, 0)
    tl.store(OUT + row, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape[0], x.shape[1]

        if self.input_size == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.int64)
            _eq_sum_col_kernel[(N,)](x, y, out, M, N, BLOCK_M=64)
            return out

        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _eq_sum_row_kernel[(M,)](x, y, out, M, N, BLOCK_N=64)
        return out
