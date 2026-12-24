import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    col = tl.arange(0, BLOCK)
    mask = col < n_cols
    x = tl.load(base + col, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    softmax = exp / tl.sum(exp, axis=0)
    result = softmax - 0.5
    tl.store(out_ptr + row * n_cols + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_sub_kernel[(x.shape[0],)](x, out, n_cols, BLOCK=BLOCK)
        return out
