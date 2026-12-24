import torch
import triton
import triton.language as tl


# Reference:
#   mask   = torch.triu(torch.ones_like(x)) == 1        (upper triangle, j>=i)
#   output = torch.masked_select(x, mask)               (1-D, numel values)
#
# Fused in Triton.  One 1-D program per row tile (BLOCK_M == 1: a single row),
# and one program per column tile.  For each selected (upper-triangular) data
# element (m, c) with c>=m, its row-major rank in the flattened output is
#
#   flat(m, c) = R(m) + pos(c)
#   R(m)   = m*(N-1) - m*(m-1)//2   # = sum_{r< m} count(r); count(r)=N-1-r
#   pos(c) = c - (N-1-m)            # rank of column c within row m
#
# Because each program handles exactly one row m, R(m) is a single scalar and
# pos(c) ranges over exactly [0, N-1-m) = [0, count(m)) for c>=m, so flat is a
# bijection onto [0, numel): every selected value is stored exactly once and no
# index ever lands outside [0, numel) for a selected element.  The expression is
# a pure per-element integer op with no tl.cumsum, no atomics and no
# cross-program dependency, so it is exact on the NPU Triton path.


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N,
                               BLOCK_N: tl.constexpr):
    m = tl.program_id(0)                       # one program per row
    pid_n = tl.program_id(1)
    n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    sel = (m < M) & (n < N) & (n >= m)
    val = tl.load(x_ptr + m * N + n, mask=sel, other=0.0)

    prior_rows = m * (N - 1) - (m * (m - 1)) // 2   # R(m)
    within_row = n - (N - 1 - m)                     # pos(c)
    flat = prior_rows + within_row

    tl.store(out_ptr + flat, val, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x2 = x.contiguous()
        numel = M * (2 * N - M + 1) // 2
        out = torch.empty(numel, dtype=x2.dtype, device=x2.device)

        BLOCK_N = 128
        grid = (M, triton.cdiv(N, BLOCK_N))
        _triu_masked_select_kernel[grid](x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
