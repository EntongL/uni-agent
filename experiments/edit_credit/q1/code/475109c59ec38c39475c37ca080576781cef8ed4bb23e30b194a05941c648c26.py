import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(X, OUT,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N
    mask = mask_m[:, None] & mask_n[None, :]
    xptr = X + rows[:, None] * N + cols[None, :]
    x = tl.load(xptr, mask=mask, other=float('-inf'))
    # softmax over dim=1 (the N columns)
    xmax = tl.max(x, 1)
    ex = tl.exp(x - xmax[:, None])
    denom = tl.sum(ex, 1)
    sm = ex / denom[:, None]
    # extract column 0 and column 1 of the softmax result
    col0 = tl.sum(tl.where(cols[None, :] == 0, sm, 0.0), 1)
    col1 = tl.sum(tl.where(cols[None, :] == 1, sm, 0.0), 1)
    res = (col0 > 0.5) | (col1 > 0.5)
    tl.store(OUT + rows, res, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_or_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
