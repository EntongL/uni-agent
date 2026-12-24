import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    y = y - 0.5
    tl.store(OUT + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch, n = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _softmax_sub_kernel[(batch,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
