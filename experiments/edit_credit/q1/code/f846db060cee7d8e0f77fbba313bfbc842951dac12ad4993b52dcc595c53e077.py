import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, dim: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if dim == 0:
        # softmax along dim 0 (columns), output shape (1, M, N)
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK_M)
        mask = rows < M
        x = tl.load(X + rows * N + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_sum = tl.sum(e, axis=0)
        y = e / e_sum
        # out is (1, M, N), contiguous, index [0, row, col] = row*N + col
        tl.store(Out + rows * N + col, y, mask=mask)
    else:
        # softmax along dim 1 (rows), output shape (M, 1, N)
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_sum = tl.sum(e, axis=0)
        y = e / e_sum
        # out is (M, 1, N), contiguous, index [row, 0, col] = row*N + col
        tl.store(Out + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty((1, M, N), dtype=x.dtype, device=x.device)
            BLOCK_M = triton.next_power_of_2(M)
            _softmax_unsqueeze_kernel[(N,)](
                x, out, M, N, dim=self.dim, BLOCK_M=BLOCK_M, BLOCK_N=triton.next_power_of_2(N),
            )
        else:
            out = torch.empty((M, 1, N), dtype=x.dtype, device=x.device)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_kernel[(M,)](
                x, out, M, N, dim=self.dim, BLOCK_M=triton.next_power_of_2(M), BLOCK_N=BLOCK_N,
            )
        return out
