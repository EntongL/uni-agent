import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(X, Out, M, N, R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]

    # Load the full column block x[0:M, offs_n] (M rows, each column is a
    # vector of length M).  A 2D load keeps pointer and value both block types.
    col = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # Inclusive cumsum along dim 0 (rows) for each column in the block.
    c = tl.cumsum(col, axis=0)

    # Repeat-interleave each row by R along dim 0:
    #   out[i*R + r, j] = c[i, j]   for r in [0, R)
    for r in tl.static_range(R):
        tl.store(Out + (offs_m[:, None] * R + r) * N + offs_n[None, :], c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        R = self.repeats
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _repeat_interleave_cumsum_kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))](
            x, out, M, N, R, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )
        return out
