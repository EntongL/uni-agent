import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, axis=0)
    y = e / s - 0.5
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        block_size = triton.next_power_of_2(n)
        _softmax_sub_kernel[(x.numel() // n,)](x, out, n, BLOCK_SIZE=block_size)
        return out
