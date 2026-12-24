import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, dim, BLOCK_N: tl.constexpr):
    # x has shape (M, N). Softmax along axis `dim`, then unsqueeze at `dim`.
    if dim == 0:
        # softmax along M; output shape (M, 1, N)
        offs_m = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        row = tl.load(X + offs_m * N + offs_n, mask=n_mask, other=float('-inf'))
        row_max = tl.max(row, axis=0)
        exp = tl.exp(row - row_max)
        out = exp / tl.sum(exp, axis=0)
        tl.store(Out + offs_m * N + offs_n, out, mask=n_mask)
    else:
        # dim == 1: softmax along N; output shape (M, N, 1)
        offs_m = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        row = tl.load(X + offs_m * N + offs_n, mask=n_mask, other=float('-inf'))
        row_max = tl.max(row, axis=0)
        exp = tl.exp(row - row_max)
        out = exp / tl.sum(exp, axis=0)
        tl.store(Out + (offs_m * N + offs_n) * 1, out, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1, N) if self.dim == 0 else (M, N, 1),
                          dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        _softmax_unsqueeze_kernel[(M,)](x, out, M, N, self.dim, BLOCK_N=BLOCK_N)
        return out
