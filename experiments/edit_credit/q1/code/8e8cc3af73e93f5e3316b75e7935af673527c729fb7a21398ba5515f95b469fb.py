import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, 0)
    out = exp / denom - 0.5

    out_base = out_ptr + row * n_cols
    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_sub_kernel[(x.shape[0],)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
