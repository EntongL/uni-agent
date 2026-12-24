import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is (batch, N), cumsum along dim 0 for each column
    col = tl.program_id(0)
    # load the entire column
    rows = tl.arange(0, BLOCK)
    mask = rows < N
    vals = tl.load(x_ptr + rows * N + col, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + rows * N + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        cols = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _cumsum_kernel[(cols,)](x, out, N, BLOCK=BLOCK)
        return out
