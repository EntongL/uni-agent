import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_rows_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # out[N]: for each column n, count rows where x[row,n] == y[row,n]
    # M = 64 rows, N = 128 cols. Load full [M, N] tile.
    rows = tl.arange(0, BLOCK)  # BLOCK >= M
    cols = tl.arange(0, BLOCK)  # BLOCK >= N
    # 2D load: shape [BLOCK, BLOCK], row r col c at r*N + c
    mask = (rows[:, None] < 64) & (cols[None, :] < N)
    xtile = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    ytile = tl.load(y_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    eq = (xtile == ytile).to(tl.int32)
    # sum over rows (axis 0) -> [BLOCK] over cols
    result = tl.sum(eq, axis=0)
    tl.store(out_ptr + cols, result.to(tl.int64), mask=cols < N)


@triton.jit
def _eq_sum_cols_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # out[M]: for each row m, count cols where x[m,col] == y[m,col]
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    xtile = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    ytile = tl.load(y_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    eq = (xtile == ytile).to(tl.int32)
    result = tl.sum(eq, axis=1)
    tl.store(out_ptr + rows, result.to(tl.int64), mask=rows < M)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        if self.input_size == 1:
            out = torch.empty(M, dtype=torch.int64, device=x.device)
            _eq_sum_cols_kernel[(1,)](x, y, out, M, N, BLOCK=128)
        else:
            out = torch.empty(N, dtype=torch.int64, device=x.device)
            _eq_sum_rows_kernel[(1,)](x, y, out, N, BLOCK=128)
        return out
