import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, n_cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    p = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, p - 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK_COLS = triton.next_power_of_2(n_cols)
        _softmax_sub_kernel[(x.shape[0],)](x, out, n_cols, BLOCK_COLS=BLOCK_COLS)
        return out
