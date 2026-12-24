import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    out = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_kernel[(x.shape[0],)](x, out, n_cols, BLOCK=BLOCK)
        y = torch.rand(x.shape[0], self.input_features, device=x.device)
        result = torch.logical_or(out, y)
        return result
