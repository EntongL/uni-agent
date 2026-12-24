import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # x is (M, N), cumsum along dim 0 for each column
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(x_ptr + rows * N + col, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + rows * N + col, result, mask=mask)


@triton.jit
def _cumsum_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # x is (M, N), cumsum along dim 1 for each row
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = int(cumsum_dim)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        if self.cumsum_dim == 0:
            BLOCK_M = triton.next_power_of_2(M)
            _cumsum_dim0_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        else:
            BLOCK_N = triton.next_power_of_2(N)
            _cumsum_dim1_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
