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
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    out = exp_x / denom
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


@triton.jit
def _logical_or_kernel(a_ptr, b_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + row * n_cols + cols, mask=mask, other=0.0)
    out = (a != 0) | (b != 0)
    tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        softmax_out = torch.empty_like(x)
        _softmax_kernel[(n_rows,)](x, softmax_out, n_cols, BLOCK=triton.next_power_of_2(n_cols))
        y = torch.rand(n_rows, n_cols, device=x.device, dtype=torch.float32)
        out = torch.empty(n_rows, n_cols, device=x.device, dtype=torch.bool)
        _logical_or_kernel[(n_rows,)](softmax_out, y, out, n_cols, BLOCK=triton.next_power_of_2(n_cols))
        return out
