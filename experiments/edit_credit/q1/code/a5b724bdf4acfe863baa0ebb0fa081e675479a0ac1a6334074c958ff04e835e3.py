import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # out = torch.diag(torch.isneginf(x)) where x is (M, N)
    # For the sub-diagonal matrix of shape (M+N-1, M+N-1):
    #   out[i, j] = isneginf(x[i, j])  if i == j and 0 <= i < M and 0 <= j < N
    #   out[i, j] = 0                   otherwise
    # We process a row tile: rows [row0, row0+BLOCK).
    # For row i, the only nonzero out[i, i] needs x[i, i] when i in [0, min(M,N)).
    # Everything else in the row is 0.

    pid = tl.program_id(0)
    row0 = pid * BLOCK_SIZE
    offs_r = row0 + tl.arange(0, BLOCK_SIZE)
    # For each row i in this tile, the only potentially nonzero column is j == i.
    # value = isneginf(x[i, i]) when i < M and i < N (and i >= 0 always)
    in_row = offs_r < (M + N - 1)
    diag_idx = offs_r  # column j == row i
    x_in = (offs_r < M) & (offs_r < N)  # i valid row of x, and j==i valid col of x
    xv = tl.load(X + offs_r * N + diag_idx, mask=x_in, other=float("-inf"))
    # isneginf: -inf -> 1, else 0
    isneg = tl.where(xv == float("-inf"), 1.0, 0.0)
    isneg = tl.where(x_in, isneg, 0.0)
    # For each row i, scatter isneg into column i; other columns 0.
    # We write the full row: for each element (i, j), value = isneg if j==i else 0.
    # Since only one column per row is nonzero, we build the row as a 2D block.
    offs_c = tl.arange(0, BLOCK_SIZE)  # not used for full width; instead write single col per row
    # We only write the diagonal element of the output row (column == row).
    # Other columns remain 0 (pre-zeroed output).
    out_addr = OUT + offs_r * (M + N - 1) + diag_idx
    tl.store(out_addr, isneg, mask=in_row)


@triton.jit
def _zero_kernel(OUT, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(OUT + offs, 0.0, mask=offs < TOTAL)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        S = M + N - 1
        out = torch.zeros((S, S), dtype=x.dtype, device=x.device)
        TOTAL = S * S
        ZERO_BLOCK = 256
        grid_z = (triton.cdiv(TOTAL, ZERO_BLOCK),)
        _zero_kernel[grid_z](out, TOTAL, BLOCK_SIZE=ZERO_BLOCK)

        DIAG_BLOCK = 64
        grid_d = (triton.cdiv(S, DIAG_BLOCK),)
        _isneginf_diag_kernel[grid_d](x, out, M, N, BLOCK_SIZE=DIAG_BLOCK)
        return out
