import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask)
    # x is a real-valued tensor; reproduce torch.isnan(x) as a boolean mask.
    is_nan = (x != x)
    # Reproduce nn.Softmax(dim=1) on the boolean mask cast to float32:
    # values are 1.0 at NaN positions and 0.0 elsewhere.
    xfloat = is_nan.to(tl.float32)
    m = tl.max(xfloat, 0)
    e = tl.exp(xfloat - m)
    denom = tl.sum(e, 0)
    y = e / denom
    tl.store(out_ptr + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _isnan_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
