import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    out = e - 0.5
    tl.store(OUT + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[1]
        BLOCK = triton.next_power_of_2(n)
        _softmax_sub_kernel[(x.shape[0],)](x, out, n, BLOCK=BLOCK)
        return out
