import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    x = tl.load(X + base + tl.arange(0, BLOCK))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    tl.store(Out + base + tl.arange(0, BLOCK), e - 0.5)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[1]
        _softmax_sub_kernel[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
