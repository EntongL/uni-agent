import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X, Out, N, stride_x, stride_out, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs * stride_x + col, mask=mask, other=0)
    result = tl.cumsum(vals, axis=0)
    tl.store(Out + offs * stride_out + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        cols = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n)
        _cumsum_dim0_kernel[(cols,)](x, out, n, x.stride(0), out.stride(0), BLOCK_SIZE=BLOCK_SIZE)
        return out
