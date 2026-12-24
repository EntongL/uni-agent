import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, N, dim, BLOCK: tl.constexpr):
    # Each program handles one row of X.
    # X has shape [3, N] when dim=1, or [N, 3] when dim=0.
    # For dim=1: rows are along axis 0, each row length N, output [3, N, 1]
    # For dim=0: rows are along axis 1, each row length N (3 elements), output [3, 1, 5]
    row = tl.program_id(0)
    if dim == 1:
        # X shape [3, N], softmax along dim 1
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        # Output shape [3, N, 1], write result to Out[row, cols, 0]
        tl.store(Out + row * N + cols, result, mask=mask)
    else:
        # dim=0: X shape [N, 3], softmax along dim 0
        # Each program handles one column (3 elements along axis 0)
        cols = tl.arange(0, BLOCK)
        mask = cols < 3
        x = tl.load(X + cols * N + row, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        result = x_exp / x_sum
        # Output shape [N, 1, 3], write result to Out[cols, 0, row]
        tl.store(Out + cols * N + row, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 1:
            N = x.shape[1]
            out = torch.empty(x.shape[0], N, 1, device=x.device, dtype=x.dtype)
            grid = (x.shape[0],)
            _softmax_unsqueeze_kernel[grid](x, out, N, self.dim, BLOCK=triton.next_power_of_2(N))
        else:
            N = x.shape[0]
            out = torch.empty(N, 1, x.shape[1], device=x.device, dtype=x.dtype)
            grid = (x.shape[1],)
            _softmax_unsqueeze_kernel[grid](x, out, N, self.dim, BLOCK=triton.next_power_of_2(x.shape[1]))
        return out
