import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if dim == 0:
        # softmax along rows (dim 0), each column
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK_M)
        mask = rows < M
        x = tl.load(X + rows * N + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_sum = tl.sum(e, axis=0)
        y = e / e_sum
        # unsqueeze dim 0: out shape (1, M, N), index [0, row, col]
        tl.store(Out + rows * N + col, y, mask=mask)
    else:
        # softmax along cols (dim 1), each row
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_sum = tl.sum(e, axis=0)
        y = e / e_sum
        # unsqueeze dim 1: out shape (M, 1, N), index [row, 0, col]
        tl.store(Out + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if self.dim == 0:
            BLOCK_M = triton.next_power_of_2(M)
            _softmax_unsqueeze_kernel[(N,)](
                x, out, M, N, self.dim, BLOCK_M=BLOCK_M, BLOCK_N=triton.next_power_of_2(N),
            )
        else:
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_kernel[(M,)](
                x, out, M, N, self.dim, BLOCK_M=triton.next_power_of_2(M), BLOCK_N=BLOCK_N,
            )
        return torch.unsqueeze(out, dim=self.dim)
