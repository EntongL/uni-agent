import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    x = tl.load(X + base + tl.arange(0, BLOCK_N))
    x = x - tl.max(x)
    exp = tl.exp(x)
    out = exp / tl.sum(exp)
    tl.store(Out + base + tl.arange(0, BLOCK_N), out)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_shape]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
