import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, OUT, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * stride_row
    out_base = OUT + row * stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom - 0.5

    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sub_kernel[(M,)](x, out, x.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
        return out
