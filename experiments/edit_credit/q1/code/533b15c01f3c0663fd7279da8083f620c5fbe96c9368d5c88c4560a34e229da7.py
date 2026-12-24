import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    X, Y, OUT,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one column (of length M).
    # Computes sum over the M rows of (X[i, j] == Y[i, j]).
    col = tl.program_id(0)
    offs = tl.arange(0, M)
    mask = offs < M
    x = tl.load(X + offs * N + col, mask=mask)
    y = tl.load(Y + offs * N + col, mask=mask)
    eq = (x == y).to(tl.int32)
    acc = tl.sum(eq, axis=0)
    tl.store(OUT + col, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            M, N = x.shape
        else:
            M, N = x.shape[0], x.shape[1]

        if self.input_size == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.int64)
            _eq_sum_kernel[(N,)](x, y, out, M, N, BLOCK_N=N)
            return out

        # Fallback: sum along dim 1 -> output shape (M,).
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        # One program per row, loop over columns.
        _eq_sum_row_kernel[(M,)](x, y, out, M, N, BLOCK_N=64)
        return out


@triton.jit
def _eq_sum_row_kernel(
    X, Y, OUT,
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask=mask)
        y = tl.load(Y + row * N + offs, mask=mask)
        eq = (x == y).to(tl.int32)
        acc += eq
    tl.store(OUT + row, tl.sum(acc, axis=0))
