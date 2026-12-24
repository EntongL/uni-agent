import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    tl.store(Out + row * N + tl.arange(0, BLOCK_N), e / tl.sum(e, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty_like(x)
        n = x.shape[self.input_shape]
        grid = (x.shape[0],)
        _softmax_kernel[grid](x, out, n, BLOCK_N=n)
        return out
