import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
