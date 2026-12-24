import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X shape [M, N], contiguous.
    # dim=0: softmax along axis 0 (length M), output [M, 1, N], strides [1, 1, M]
    # dim=1: softmax along axis 1 (length N), output [M, N, 1], strides [N, 1, 1]
    row = tl.program_id(0)
    if dim == 0:
        # softmax along axis 0: load column `row`, length M
        rows = tl.arange(0, BLOCK_M)
        mask = rows < M
        x = tl.load(X + rows * N + row, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        # output [M, 1, N]: out[r, 0, row] at flat offset r * 1 + row
        tl.store(Out + rows + row, result, mask=mask)
    else:
        # softmax along axis 1: load row `row`, length N
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        # output [M, N, 1]: out[row, c, 0] at flat offset row * N + c
        tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        if self.dim == 0:
            # output shape [M, 1, N], strides [1, 1, M]
            out = torch.empty(M, 1, N, device=x.device, dtype=x.dtype)
            out = out.as_strided((M, 1, N), (1, 1, M))
            grid = (N,)
            _softmax_unsqueeze_kernel[grid](x, out, M, N, self.dim,
                                            BLOCK_M=triton.next_power_of_2(M),
                                            BLOCK_N=triton.next_power_of_2(N))
        else:
            # output shape [M, N, 1], strides [N, 1, 1]
            out = torch.empty(M, N, 1, device=x.device, dtype=x.dtype)
            grid = (M,)
            _softmax_unsqueeze_kernel[grid](x, out, M, N, self.dim,
                                            BLOCK_M=triton.next_power_of_2(M),
                                            BLOCK_N=triton.next_power_of_2(N))
        return out
