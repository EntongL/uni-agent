import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + cols)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0) - 0.5
    tl.store(Out + row * N + cols, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[1]
        _softmax_sub_kernel[(x.shape[0],)](x, out, n, BLOCK_N=n)
        return out
