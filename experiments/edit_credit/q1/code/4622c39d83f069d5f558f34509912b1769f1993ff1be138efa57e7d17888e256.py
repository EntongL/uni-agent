import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    p = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + cols, p - 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[1]
        block_n = triton.next_power_of_2(n)
        _softmax_sub_kernel[(x.shape[0],)](x, out, n, BLOCK_N=block_n)
        return out
