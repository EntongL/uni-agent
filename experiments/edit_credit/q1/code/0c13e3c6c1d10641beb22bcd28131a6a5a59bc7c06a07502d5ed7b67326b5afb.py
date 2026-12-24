import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    res = e / s - 0.5
    tl.store(out_ptr + row * N + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sub_kernel[(x.shape[0],)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
