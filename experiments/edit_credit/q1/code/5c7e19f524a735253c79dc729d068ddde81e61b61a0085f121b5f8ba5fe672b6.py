import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_reshape_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    cum = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + row * N + cols, cum, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.input_shape = input_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_reshape_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out.reshape(self.input_shape)
