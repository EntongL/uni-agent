import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr, n_cols, clamp_val, stride_row):
    row = tl.program_id(0)
    cols = tl.arange(0, 128)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    out = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * stride_row + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        _clamp_softmax_kernel[(n_rows,)](
            x, out, n_cols, self.clamp_val, n_cols
        )
        return out
