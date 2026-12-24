import torch
import triton
import triton.language as tl


# Operator: y[m, c] = sum_{r <= m} log(x[r, c])  (inclusive cumsum of log along dim 0)
#
# Each program owns one output row m and one column-tile of BLOCK_N contiguous
# columns.  It streams the columns [0, m] (the causal prefix of the column) with
# tl.load / tl.log / tl.sum and stores the per-column running sum to global
# memory, so no large intermediate is held in registers.
@triton.jit
def _log_cumsum_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    nt = tl.program_id(1)

    col = nt * BLOCK_N + tl.arange(0, BLOCK_N)
    cmask = col < N
    base = X + col

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(m + 1):
        x = tl.load(base + r * N, mask=cmask, other=1.0)
        acc += tl.sum(tl.log(x)[None, :], axis=0)
    tl.store(Out + m * N + col, acc, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (M, triton.cdiv(N, BLOCK_N))
        _log_cumsum_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
