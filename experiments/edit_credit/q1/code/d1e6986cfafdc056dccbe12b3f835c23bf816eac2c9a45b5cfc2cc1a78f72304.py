import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N), cumsum along dim 0 for each column
    # Each program handles one column (or group of columns)
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(x_ptr + rows * N + col, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + rows * N + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        if self.cumsum_dim == 0:
            M, N = x.shape[0], x.shape[1]
            BLOCK_M = triton.next_power_of_2(M)
            _cumsum_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=1)
        else:
            # cumsum along dim 1: transpose, cumsum dim 0, transpose back
            x_t = x.t().contiguous()
            out_t = torch.empty_like(x_t)
            M, N = x_t.shape[0], x_t.shape[1]
            BLOCK_M = triton.next_power_of_2(M)
            _cumsum_kernel[(N,)](x_t, out_t, M, N, BLOCK_M=BLOCK_M, BLOCK_N=1)
            out = out_t.t().contiguous()
        return out
