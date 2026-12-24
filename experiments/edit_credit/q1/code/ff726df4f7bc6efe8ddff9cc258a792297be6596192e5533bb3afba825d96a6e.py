import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = rows < M
    n_mask = cols < N
    mask = m_mask[:, None] & n_mask[None, :]
    idx = tl.load(Indices + cols, mask=n_mask, other=0)
    idx2d = tl.broadcast_to(idx[None, :], (BLOCK_M, BLOCK_N))
    ptrs = X + rows[:, None] * N + idx2d
    vals = tl.load(ptrs, mask=mask, other=float('inf'))
    out_vals = tl.where(mask, vals, float('inf'))
    tl.store(Out + rows, tl.min(out_vals, axis=1), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_N = triton.next_power_of_2(N)
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _index_select_min_kernel[grid](
            x, indices, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
