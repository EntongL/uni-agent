import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub05_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom - 0.5
    tl.store(out_ptr + row * n_cols + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (x.shape[0],)
        _softmax_sub05_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
