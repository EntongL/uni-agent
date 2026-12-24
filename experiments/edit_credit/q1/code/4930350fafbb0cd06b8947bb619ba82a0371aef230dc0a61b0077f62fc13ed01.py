import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_last_dim_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, 0)
    y = e / e_sum
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty_like(x)
        N = x.shape[-1]
        M = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_last_dim_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
