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
    e = tl.exp(x - x_max)
    softmax = e / tl.sum(e, axis=0)
    y = tl.load(y_ptr + row * n_cols + cols, mask=mask, other=0.0)
    result = (softmax != 0) | (y != 0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        y = torch.rand(n_rows, self.input_features, device=x.device)
        out = torch.empty(n_rows, n_cols, device=x.device, dtype=torch.bool)
        _softmax_or_kernel[(n_rows,)](x, y, out, n_cols, BLOCK=triton.next_power_of_2(n_cols))
        return out
