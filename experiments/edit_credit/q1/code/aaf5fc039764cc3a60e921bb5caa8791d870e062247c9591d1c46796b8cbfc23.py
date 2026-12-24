import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, M, BLOCK_M: tl.constexpr):
    # 2D tiling: each program handles a block of rows [row_start, row_start+BLOCK_M)
    # for all M columns. cumsum is along dim 0 (rows).
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, M)
    row_mask = rows < N
    # row index r -> flat offset r * M
    base = rows[:, None] * M + cols[None, :]
    x = tl.load(X + base, mask=row_mask[:, None], other=0.0)
    lx = tl.log(x)
    cum = tl.cumsum(lx, axis=0)
    tl.store(Y + base, cum, mask=row_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        y = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(1, N))
        grid = (triton.cdiv(N, BLOCK_M),)
        _log_cumsum_kernel[grid](x, y, N, M, BLOCK_M=BLOCK_M)
        return y
