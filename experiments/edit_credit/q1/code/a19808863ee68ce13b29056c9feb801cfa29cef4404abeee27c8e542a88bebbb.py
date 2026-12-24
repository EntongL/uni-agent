import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, DIM: tl.constexpr, BLOCK: tl.constexpr):
    # X shape [M, N], contiguous.
    # DIM=0: softmax along axis 0, output [1, M, N] (contiguous)
    # DIM=1: softmax along axis 1, output [M, 1, N] (contiguous)
    if DIM == 0:
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK)
        mask = rows < M
        x = tl.load(X + rows * N + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        tl.store(Out + rows * N + col, result, mask=mask)
    else:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        if self.dim == 0:
            out = torch.empty(1, M, N, device=x.device, dtype=x.dtype)
            grid = (N,)
            block = triton.next_power_of_2(M)
        else:
            out = torch.empty(M, 1, N, device=x.device, dtype=x.dtype)
            grid = (M,)
            block = triton.next_power_of_2(N)
        _softmax_unsqueeze_kernel[grid](x, out, M, N, DIM=self.dim, BLOCK=block)
        return out
