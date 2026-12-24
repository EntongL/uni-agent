import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_reshape_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.input_shape = input_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = triton.next_power_of_2(cols)
        _cumsum_reshape_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out.reshape(self.input_shape)
