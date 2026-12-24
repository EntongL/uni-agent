import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * N
    y_base = Y + row * N

    m = tl.full((), float('-inf'), tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        m = tl.maximum(m, tl.max(x, 0))

    l = tl.zeros((), tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        p = tl.exp(x - m)
        p = tl.where(mask, p, 0.0)
        l += tl.sum(p, 0)

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        p = tl.exp(x - m) / l
        tl.store(y_base + offs, p - 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        if N > BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sub_kernel[(B,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
