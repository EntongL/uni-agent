import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    # numerical stability: if m is -inf (all masked), guard against nan
    m = tl.where(m == float('-inf'), 0.0, m)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    s = e / denom
    s = s - 0.5
    tl.store(Y + base + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sub_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
