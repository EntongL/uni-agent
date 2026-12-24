import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    # X shape [M, N], softmax along axis 0 (length M)
    # output [M, 1, N], strides [1, 1, M]
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    x = tl.load(X + rows * N + col, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    result = x_exp / x_sum
    tl.store(Out + rows + col, result, mask=mask)


@triton.jit
def _softmax_dim1_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    # X shape [M, N], softmax along axis 1 (length N)
    # output [M, N, 1], strides [N, 1, 1]
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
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
            out = torch.empty(M, 1, N, device=x.device, dtype=x.dtype)
            out = out.as_strided((M, 1, N), (1, 1, M))
            grid = (N,)
            _softmax_dim0_kernel[grid](x, out, M, N, BLOCK_M=triton.next_power_of_2(M))
        else:
            out = torch.empty(M, N, 1, device=x.device, dtype=x.dtype)
            grid = (M,)
            _softmax_dim1_kernel[grid](x, out, M, N, BLOCK_N=triton.next_power_of_2(N))
        return out
