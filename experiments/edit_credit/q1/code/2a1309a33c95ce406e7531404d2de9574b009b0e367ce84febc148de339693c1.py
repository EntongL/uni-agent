import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(x_ptr, y_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    s = exp / tl.sum(exp, axis=0)
    y = tl.load(y_ptr + row * n_cols + cols, mask=mask, other=0.0)
    result = tl.where((s != 0) | (y != 0), 1.0, 0.0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        out = torch.empty_like(x)
        y = torch.rand(x.shape[0], self.input_features, device=x.device)
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_or_kernel[(x.shape[0],)](x, y, out, n_cols, BLOCK=BLOCK)
        return out
